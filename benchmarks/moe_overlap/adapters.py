"""V1 public Global Clos / V2 public Elastic, with one canonical expert-row view."""

from dataclasses import dataclass

import torch


@dataclass
class DispatchContext:
    handle: object
    expert_counts: object = None
    token_rows: object = None
    topk_slots: object = None
    expert_gates: object = None
    received_rows: int = 0
    recv_topk_idx: object = None
    recv_topk_weights: object = None


class LocalRoutingReference:
    """CPU-only routing transport, for math checks; never an NPU performance result."""

    def __init__(self, experts):
        self.experts = experts

    def dispatch(self, x, routes, gates):
        token_rows, topk_slots = torch.nonzero(routes >= 0, as_tuple=True)
        expert_ids = routes[token_rows, topk_slots]
        order = torch.argsort(expert_ids, stable=True)
        token_rows, topk_slots, expert_ids = token_rows[order], topk_slots[order], expert_ids[order]
        dispatch_ctx = DispatchContext(
            None,
            torch.bincount(expert_ids, minlength=self.experts),
            token_rows,
            topk_slots,
            gates[token_rows, topk_slots],
            x.shape[0],
        )
        return x[token_rows], dispatch_ctx, None

    def wait(self, event):
        pass

    def unpack_expert_inputs(self, recv_tokens, dispatch_ctx):
        return recv_tokens, dispatch_ctx.expert_gates, dispatch_ctx.expert_counts

    def cached_dispatch(self, dy, dispatch_ctx):
        return dy[dispatch_ctx.token_rows], None

    def pack_gradient(self, dy, dispatch_ctx):
        return dy

    def prepare_combine(self, x, dispatch_ctx):
        return x

    def combine(self, x, dispatch_ctx):
        out = torch.zeros((dispatch_ctx.received_rows, x.shape[-1]), device=x.device, dtype=x.dtype)
        out.index_add_(0, dispatch_ctx.token_rows, x)
        return out, None

    def destroy(self):
        pass


class DeepEPAdapter:
    def __init__(self, config, group, backend):
        self.config = config
        self.v1 = config.api == "v1_global_clos"
        self.buffer = None
        self.core_counts = None
        if self.v1:
            # Same public factory and workspace queries as PR 217; no transport override.
            dispatch_config, combine_config = (
                backend.Buffer.get_dispatch_config(config.ep),
                backend.Buffer.get_combine_config(config.ep),
            )
            hidden_bytes = config.hidden * 2
            nvl_buffer_bytes = max(
                x.get_nvl_buffer_size_hint(hidden_bytes, config.ep) for x in (dispatch_config, combine_config)
            )
            rdma_buffer_bytes = max(
                x.get_rdma_buffer_size_hint(hidden_bytes, config.ep) for x in (dispatch_config, combine_config)
            )
            self.buffer = backend.Buffer(
                group, nvl_buffer_bytes, rdma_buffer_bytes, machine_type="global_clos", explicitly_destroy=True
            )
            buffer_class = type(self.buffer)
            buffer_class.set_num_sms(config.num_sms)
            self.dispatch_config, self.combine_config = (
                buffer_class.get_dispatch_config(config.ep),
                buffer_class.get_combine_config(config.ep),
            )
        else:
            # Force HT even for small smoke inputs: LL has different training semantics.
            self.buffer = backend.ElasticBuffer(
                group=group,
                num_max_tokens_per_rank=max(config.tokens, 257),
                hidden=config.hidden,
                num_topk=config.topk,
                explicitly_destroy=True,
                machine_type="global_clos",
            )

    def wait(self, event):
        if event is None:
            raise RuntimeError("Expected an asynchronous completion event")
        event.current_stream_wait()

    def dispatch(self, x, routes, gates):
        previous_event = self.buffer.capture()
        if self.v1:
            num_tokens_per_rank, num_tokens_per_rdma_rank, num_tokens_per_expert, is_token_in_rank, layout_event = (
                self.buffer.get_dispatch_layout(
                    routes,
                    self.config.experts,
                    previous_event=previous_event,
                    async_finish=True,
                    allocate_on_comm_stream=True,
                )
            )
            recv_tokens, recv_topk_idx, recv_topk_weights, expert_counts, handle, completion_event = (
                self.buffer.dispatch(
                    x,
                    topk_idx=routes,
                    topk_weights=gates,
                    num_tokens_per_rank=num_tokens_per_rank,
                    num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
                    num_tokens_per_expert=num_tokens_per_expert,
                    is_token_in_rank=is_token_in_rank,
                    config=self.dispatch_config,
                    previous_event=layout_event,
                    async_finish=True,
                    allocate_on_comm_stream=True,
                )
            )
            return (
                recv_tokens,
                DispatchContext(handle, recv_topk_idx=recv_topk_idx, recv_topk_weights=recv_topk_weights),
                completion_event,
            )
        recv_tokens, recv_topk_idx, recv_topk_weights, handle, completion_event = self.buffer.dispatch(
            x,
            topk_idx=routes,
            topk_weights=gates,
            num_experts=self.config.experts,
            do_expand=self.config.do_expand,
            expert_alignment=1,
            previous_event=previous_event,
            async_with_compute_stream=True,
            allocate_on_comm_stream=True,
            num_sms=self.config.dispatch_num_sms,
        )
        effective_dispatch = handle.num_sms
        self.core_counts = dict(
            dispatch=effective_dispatch,
            combine=self.config.combine_num_sms or effective_dispatch,
            reduce=self.config.reduce_num_sms or effective_dispatch,
        )
        return (
            recv_tokens,
            DispatchContext(handle, recv_topk_idx=recv_topk_idx, recv_topk_weights=recv_topk_weights),
            completion_event,
        )

    def unpack_expert_inputs(self, recv_tokens, dispatch_ctx):
        if self.v1 or not self.config.do_expand:
            recv_topk_idx, recv_topk_weights = dispatch_ctx.recv_topk_idx, dispatch_ctx.recv_topk_weights
            # Compact transport has one row per received token, possibly routed
            # to several local experts. Preserve every valid slot, including
            # duplicates, and group rows for the existing expert GMM pipeline.
            with torch.profiler.record_function("moe/layout/group_compact_tokens"):
                token_rows, topk_slots = torch.nonzero(recv_topk_idx >= 0, as_tuple=True)
                expert_ids = recv_topk_idx[token_rows, topk_slots].long()
                order = torch.argsort(expert_ids, stable=True)
                token_rows, topk_slots, expert_ids = token_rows[order], topk_slots[order], expert_ids[order]
                dispatch_ctx.token_rows, dispatch_ctx.topk_slots = token_rows, topk_slots
                dispatch_ctx.expert_gates = recv_topk_weights[token_rows, topk_slots]
                dispatch_ctx.received_rows = recv_tokens.shape[0]
                dispatch_ctx.expert_counts = torch.bincount(expert_ids, minlength=self.config.experts // self.config.ep)
                return recv_tokens[token_rows], dispatch_ctx.expert_gates, dispatch_ctx.expert_counts
        dispatch_ctx.expert_gates = dispatch_ctx.recv_topk_weights
        expert_counts = dispatch_ctx.handle.num_recv_tokens_per_expert_list
        dispatch_ctx.expert_counts = torch.tensor(expert_counts, dtype=torch.int64, device=recv_tokens.device)
        if sum(expert_counts) != recv_tokens.shape[0]:
            raise RuntimeError("Unexpected expanded expert layout")
        return recv_tokens, dispatch_ctx.expert_gates, dispatch_ctx.expert_counts

    def cached_dispatch(self, dy, dispatch_ctx):
        previous_event = self.buffer.capture()
        if self.v1:
            recv_tokens, _, _, _, _, completion_event = self.buffer.dispatch(
                dy,
                handle=dispatch_ctx.handle,
                config=self.dispatch_config,
                previous_event=previous_event,
                async_finish=True,
                allocate_on_comm_stream=True,
            )
        else:
            recv_tokens, _, _, _, completion_event = self.buffer.dispatch(
                dy,
                handle=dispatch_ctx.handle,
                previous_event=previous_event,
                do_cpu_sync=False,
                do_expand=self.config.do_expand,
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
            )
        return recv_tokens, completion_event

    def pack_gradient(self, dy, dispatch_ctx):
        if self.v1 or not self.config.do_expand:
            with torch.profiler.record_function("moe/layout/gather_compact_gradient"):
                return dy[dispatch_ctx.token_rows]
        return dy

    def prepare_combine(self, x, dispatch_ctx):
        if not self.v1 and self.config.do_expand:
            return x.contiguous()
        with torch.profiler.record_function("moe/layout/aggregate_compact_outputs"):
            out = torch.zeros((dispatch_ctx.received_rows, x.shape[-1]), device=x.device, dtype=torch.float32)
            out.index_put_((dispatch_ctx.token_rows,), x.float(), accumulate=True)
            return out.to(x.dtype)

    def combine(self, x, dispatch_ctx):
        # All dtype/layout conversions precede capture: avoid producer/consumer races.
        if not x.is_contiguous():
            raise ValueError("Prepare contiguous combine input before capture")
        previous_event = self.buffer.capture()
        if self.v1:
            y, _, completion_event = self.buffer.combine(
                x,
                dispatch_ctx.handle,
                config=self.combine_config,
                previous_event=previous_event,
                async_finish=True,
                allocate_on_comm_stream=True,
            )
        else:
            options = {}
            if self.config.combine_num_sms:
                options["combine_num_sms"] = self.config.combine_num_sms
            if self.config.reduce_num_sms:
                options["reduce_num_sms"] = self.config.reduce_num_sms
            y, _, completion_event = self.buffer.combine(
                x,
                dispatch_ctx.handle,
                previous_event=previous_event,
                async_with_compute_stream=True,
                allocate_on_comm_stream=True,
                **options,
            )
        return y, completion_event

    def destroy(self):
        if self.buffer is not None:
            self.buffer.destroy()
            self.buffer = None
