# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""MegaMoE public inputs, collective resources and native execution plans."""

from __future__ import annotations

from functools import lru_cache
import importlib
import math
import numbers
import threading
from typing import TYPE_CHECKING

from deep_ep._runtime import Runtime, integer, warn_unclosed
from deep_ep._native import npu_api, require_native
from deep_ep._store import StoreGroup
from .hybrid_schedule import ALL as HYBRID_ALL
from .validation import check_routing, collective_check

if TYPE_CHECKING:
    from torch import Tensor
    from torch.distributed import ProcessGroup

    WeightPair = tuple[Tensor, Tensor]


@lru_cache(maxsize=1)
def _extension():
    core = require_native("MegaMoE")
    if not hasattr(core, "create_megamoe_runtime"):
        raise RuntimeError("Install a wheel with the MegaMoE inference or BF16 component enabled")
    try:
        extension = importlib.import_module(__package__ + "._C")
    except ImportError as error:
        raise ImportError("Cannot load MegaMoE Beta: check matching Torch, torch_npu, CANN and SHMEM") from error
    if getattr(extension, "api_protocol", None) != 10:
        raise RuntimeError("MegaMoE Python/native versions differ; rebuild and reinstall the complete Beta wheel")
    if getattr(extension, "jit_enabled", False):
        import os
        from pathlib import Path
        import deep_ep

        extension.init_megamoe_jit(str(Path(deep_ep.__file__).resolve().parent), os.environ.get("ASCEND_HOME_PATH", ""))
    return extension


class _MegaRuntime(Runtime):
    _megamoe = True

    def __init__(self, group, capacity, timeout=120, *, bf16=False, backend="mte", debug_collectives=False, **kwargs):
        self._megamoe = not bf16
        self._megamoe_train = bf16
        self._megamoe_backend = backend
        super().__init__(group, capacity, timeout, debug_collectives=debug_collectives, **kwargs)

    def use_bf16_caller_stream(self):
        # The buffer lock orders submissions on the host. Order the shared SHMEM window
        # on the device as well when successive BF16 calls use different streams.
        caller = npu_api().current_stream(self.device)
        if caller != self.stream:
            caller.wait_stream(self.stream)
            self.stream = caller
        return caller


def _pair(value, name):
    if not isinstance(value, tuple) or len(value) != 2:
        raise TypeError(f"{name} must be (quantized_data, E8M0_scales)")
    return value


def _check_fp4_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    # 请求 NZ(29) 不等于返回码必为29：torch_npu 将 FP4 C0=32 映射成 uint8 C0=16(50)。
    # 不能放行所有 NZ 子格式，uint8 C0=32(51) 并非本路径的打包布局。
    if actual not in (29, 50):
        raise ValueError(
            f"{name}: packed FP4 weights require NZ format 29 or 50 (NZ_C0_16), "
            f"got format={actual}, dtype={weight.dtype}, shape={tuple(weight.shape)}; "
            "call transform_weights_for_mega_moe on raw ND weights once"
        )


def _check_shared_fp8_weight_format(weight, name):
    import torch_npu

    actual = torch_npu.get_npu_format(weight)
    if actual not in (29, 51):
        raise ValueError(
            f"{name}: shared FP8 weights require NZ format 29 or 51 (NZ_C0_32), got format={actual}; "
            "call transform_weights_for_mega_moe(..., shared=True) on raw ND weights once"
        )


class SymmBuffer:
    """Collective resource owner. All ranks construct/call/destroy in the same order.

    num_experts is global; intermediate_hidden is the post-SwiGLU width.
    Calls use nonempty batches and serialize on one device stream per buffer.
    Differentiable BF16 forwards retain independent states for their backwards.
    """

    _ll_view = False
    _ll_heap_offset = 0

    @staticmethod
    def mixed_ll(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                 num_shared_experts=1, *, ranks_per_node=8, timeout=120):
        """Create EP64 .a4w4/.a8w4 Hybrid LL (S1) and .a8w8 MTE (S0) layer buffers.

        All ranks must prepare and submit the same modes and sizes in the same
        order. Use the matching public forward with each view. Call destroy()
        on the owner before tearing down the HCCL group.
        """
        from .mixed_ll import MixedLL

        return MixedLL(group, num_experts, num_max_tokens_per_rank, num_topk, hidden, intermediate_hidden,
                       num_shared_experts, ranks_per_node, timeout)

    def __init__(
        self,
        group: ProcessGroup | StoreGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        num_shared_experts: int = 0,
        mma_type: str = "fp8xfp4",
        activation: str = "swiglu",
        *,
        ranks_per_node: int = 0,
        timeout: int = 120,
        need_grad: bool = False,
        gmm1_save_type: str = "bf16",
        max_recv_tokens: int | None = None,
        debug_collectives: bool = False,
        save_dispatched_x: bool = True,
        route_weight_before_quant: bool = False,
        variable_token_counts: bool = False,
        combine_transport: str = "auto",
        early_reduce: bool = False,
        wave_groups: int = 0,
        dispatch_slots: int = 0,
        a4_mte_schedule: int = 0,
        hybrid_schedule: int = 0,
        hybrid_ll: bool = False,
    ):
        import torch
        import torch.distributed as dist

        if not isinstance(group, (StoreGroup, dist.ProcessGroup)):
            raise TypeError("Pass a StoreGroup or an initialized ProcessGroup explicitly")
        size = group.size() if isinstance(group, StoreGroup) else dist.get_world_size(group)
        bf16 = mma_type == "bf16xbf16"
        session_backend = "mte"
        mte_capable = True
        urma_capable = False
        urma_clos = False
        peer_put = False
        ht_a4 = False
        error = None
        try:
            integer("num_experts", num_experts, 1, 2048 if bf16 else 16384)
            integer("num_max_tokens_per_rank", num_max_tokens_per_rank, 1, 16384 if bf16 else 65536)
            integer("num_topk", num_topk, 1, min(32, num_experts))
            integer("hidden", hidden, 256 if bf16 else 256, 131072 if bf16 else 8192)
            integer("intermediate_hidden", intermediate_hidden, 256, 131072 if bf16 else 16384)
            integer("num_shared_experts", num_shared_experts, 0, 8)
            integer("world_size", size, 2, 1024 if bf16 else 128)
            integer("ranks_per_node", ranks_per_node, 0, size)
            integer("timeout", timeout, 1, 3600 if bf16 else 300)
            integer("wave_groups", wave_groups, 0, 16)
            integer("dispatch_slots", dispatch_slots, 0, 6)
            if dispatch_slots == 1:
                raise ValueError("dispatch_slots must be 0 (automatic) or 2..6")
            integer("a4_mte_schedule", a4_mte_schedule, 0, 7)
            integer("hybrid_schedule", hybrid_schedule, 0, HYBRID_ALL)
            if type(hybrid_ll) is not bool or (hybrid_ll and not (
                    combine_transport == "hybrid" and size == 64 and ranks_per_node == 8 and
                    mma_type in ("fp8xfp4", "fp4xfp4") and num_experts in (384, 448) and hidden == 5120 and
                    intermediate_hidden == 2304 and num_shared_experts == 1 and num_topk == 6 and
                    route_weight_before_quant and not variable_token_counts and num_max_tokens_per_rank <= 1024
                    and not (wave_groups or dispatch_slots or hybrid_schedule or early_reduce or a4_mte_schedule))):
                raise ValueError("hybrid_ll requires fixed EP64 W4 E384/E448 S1 Hybrid without legacy tuning")
            if hybrid_ll and (not hasattr(_extension(), "ll_a8_forward") or not dist.is_initialized()):
                raise RuntimeError("hybrid_ll requires an LL-enabled wheel and initialized HCCL process group")
            if hybrid_schedule and (size != 64 or ranks_per_node != 8 or combine_transport != "hybrid"
                                    or num_shared_experts != 1 or a4_mte_schedule or wave_groups == 1):
                raise ValueError("hybrid_schedule requires EP64 Hybrid, eight ranks/node, S1 and multi-group waves")
            # Select before workspace sizing. Each AIV0 needs a completion
            # slot when AIV1 can start dispatch during the shared projection.
            if (not a4_mte_schedule and mma_type == "fp4xfp4" and size == 8 and num_experts == 384
                    and num_shared_experts == 1 and num_max_tokens_per_rank == 1024
                    and hidden == 5120 and intermediate_hidden == 2304 and num_topk == 6
                    and route_weight_before_quant and not variable_token_counts and activation == "swiglu"
                    and combine_transport != "hybrid"):
                a4_mte_schedule = 4
                # Keep custom wave/dispatch settings on the configurable plan.
                ht_a4 = (not wave_groups and not dispatch_slots and not early_reduce
                         and hasattr(_extension(), "ht_a4_init") and hasattr(_extension(), "ht_a4_forward"))
            if a4_mte_schedule and (
                mma_type != "fp4xfp4" or size not in (8, 16, 32) or combine_transport == "hybrid"
                or (a4_mte_schedule & 4 and num_shared_experts != 1)
            ):
                raise ValueError("a4_mte_schedule requires EP8/16/32 A4W4 MTE, shared overlap also requires S1")
            tune = early_reduce or wave_groups or dispatch_slots or a4_mte_schedule or hybrid_schedule
            if type(early_reduce) is not bool or (tune and not (
                    num_experts in (384, 448) and num_topk == 6
                    and num_max_tokens_per_rank <= 1024 and hidden == 5120 and intermediate_hidden == 2304
                    and mma_type in ("fp8xfp4", "fp4xfp4") and num_shared_experts <= 1
                    and route_weight_before_quant and not variable_token_counts and activation == "swiglu")):
                raise ValueError("Tuning requires the fixed-length DeepGEMM Flash preset")
            if combine_transport not in ("auto", "mte", "hybrid"):
                raise ValueError("combine_transport must be auto, mte or hybrid")
            if mma_type not in {"fp8xfp4", "fp4xfp4", "fp8xfp8", "bf16xbf16"}:
                raise ValueError("Only SwiGLU with fp8xfp4, fp4xfp4, fp8xfp8 or bf16xbf16 is supported")
            if activation != "swiglu" and (activation != "swiglu_soft_clamp" or mma_type != "fp8xfp4"):
                raise ValueError("Expected swiglu, or swiglu_soft_clamp with fp8xfp4")
            if bf16:
                if hidden % 256 or intermediate_hidden % 256:
                    raise ValueError("hidden must be divisible by 256; intermediate_hidden by 256")
            else:
                from .backend import mte_config_supported, select_session_backend, urma_config_supported

                ext_probe = _extension()
                mte_capable = mte_config_supported(
                    size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    mma_type,
                    num_shared_experts,
                )
                urma_ok = urma_config_supported(
                    ext_probe,
                    size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    mma_type,
                    num_shared_experts,
                )
                if hidden % 64 or intermediate_hidden % 128:
                    raise ValueError("hidden must be divisible by 64; intermediate_hidden by 128")
                if mma_type == "fp4xfp4" and (not mte_capable or not route_weight_before_quant):
                    raise ValueError("A4W4 requires E384/448 evenly sharded (1-128 experts per rank), "
                                     "H5120 I2304 K6 S0/1, fixed BS <= 1024 "
                                     "and route_weight_before_quant=True")
                if not mte_capable and not urma_ok:
                    if hidden < 1024 or intermediate_hidden > 4096:
                        raise ValueError("Shape outside MTE bounds [H>=1024, I<=4096] and unsupported by URMA")
                session_backend = select_session_backend(
                    ext_probe,
                    size,
                    num_experts,
                    num_max_tokens_per_rank,
                    num_topk,
                    hidden,
                    intermediate_hidden,
                    mma_type,
                    num_shared_experts,
                )
                if combine_transport != "auto" or tune:
                    if not mte_capable:
                        raise ValueError("Explicit Combine transport requires an MTE compute plan")
                    session_backend = "mte"
                # Do not enable peer puts based only on the presence of a global QP table.
                # Legacy post-weighted callers must keep the mainline MTE session even
                # for a matching shape. Auto only reserves queues for Flash layouts.
                if (size == 64 and hidden == 5120 and intermediate_hidden == 2304
                        and num_topk == 6 and num_experts in (384, 448) and num_shared_experts in (0, 1)
                        and mma_type in ("fp8xfp4", "fp4xfp4") and not variable_token_counts and not need_grad
                        and activation == "swiglu" and session_backend == "mte" and combine_transport != "mte"
                        and ranks_per_node == 8 and num_max_tokens_per_rank <= 1024
                        and (route_weight_before_quant or combine_transport == "hybrid")):
                    import os
                    from .backend import _board_supports_udma, get_backend_override
                    eligible = num_shared_experts == 1 or mma_type == "fp4xfp4" or combine_transport == "hybrid"
                    peer_put = (eligible and get_backend_override() is None and _board_supports_udma()
                                and os.getenv("DEEPEP_MEGAMOE_RESOURCE_MODE", "") in ("", "dedicated"))
                if combine_transport == "hybrid" and not peer_put:
                    raise ValueError("Hybrid Combine requires EP64, BS <= 1024, 8 consecutive ranks per node, "
                                     "auto backend and dedicated UDMA queues")
                urma_capable = session_backend == "urma"
                if urma_capable:
                    import os

                    raw_urma_clos = os.environ.get("DEEPEP_MEGAMOE_URMA_CLOS", "").strip()
                    if raw_urma_clos not in ("", "0", "1"):
                        raise ValueError("DEEPEP_MEGAMOE_URMA_CLOS must be 0 or 1")
                    urma_clos = raw_urma_clos == "1"
            if mma_type not in ("fp8xfp4", "fp4xfp4") and num_shared_experts:
                raise ValueError("Shared experts currently require FP8xFP4 weights")
            if type(route_weight_before_quant) is not bool or type(variable_token_counts) is not bool:
                raise TypeError("route_weight_before_quant and variable_token_counts must be bool")
            if variable_token_counts and mma_type != "fp8xfp4":
                raise ValueError("Variable token counts require FP8xFP4")
            if route_weight_before_quant and (mma_type not in ("fp8xfp4", "fp4xfp4") or num_topk > 8):
                raise ValueError("Pre-quantization route weighting requires FP8xFP4 with TopK <= 8")
            if num_experts % size or num_experts // size > (32 if bf16 else 128):
                raise ValueError(f"Experts must divide EP, with at most {32 if bf16 else 128} local experts")
            if (
                type(need_grad) is not bool
                or type(debug_collectives) is not bool
                or type(save_dispatched_x) is not bool
            ):
                raise TypeError("need_grad, debug_collectives and save_dispatched_x must be bool")
            if gmm1_save_type not in {"bf16", "none", "mxfp8"}:
                raise ValueError("gmm1_save_type must be bf16, none or mxfp8")
            if bf16:
                if max_recv_tokens is None and not need_grad:
                    max_recv_tokens = _extension()._inference_max_recv_tokens(
                        num_max_tokens_per_rank, size, num_topk, num_experts // size
                    )
                integer("max_recv_tokens", max_recv_tokens, 1, (1 << 31) - 1)
            elif not save_dispatched_x or need_grad or max_recv_tokens is not None or gmm1_save_type != "bf16":
                raise ValueError("Training and receive-capacity settings require bf16xbf16")
            if ranks_per_node and size % ranks_per_node:
                raise ValueError("ranks_per_node must divide EP (contiguous node-major ranks)")
        except (TypeError, ValueError, ImportError, RuntimeError) as failure:
            error = str(failure)
        # 在进入 SHMEM 之前共同校验布局，不能各 rank 各自选择通信偏移。
        config = (
            num_experts,
            num_max_tokens_per_rank,
            num_topk,
            hidden,
            intermediate_hidden,
            num_shared_experts,
            mma_type,
            activation,
            ranks_per_node,
            timeout,
            need_grad,
            gmm1_save_type,
            max_recv_tokens,
            debug_collectives,
            save_dispatched_x,
            route_weight_before_quant,
            variable_token_counts,
            combine_transport,
            early_reduce,
            wave_groups,
            dispatch_slots,
            a4_mte_schedule,
            hybrid_schedule,
            peer_put,
            session_backend,
            urma_clos,
        )
        if self._ll_view:
            config += ("mixed_ll",)
        if hybrid_ll:
            config += ("hybrid_ll",)
        if ht_a4:
            config += ("ht_a4",)
        collective_check(group, "configuration", error, config)
        ext = _extension()
        mte_symm_bytes = 0
        urma_symm_bytes = 0
        mte_max_tokens = num_max_tokens_per_rank
        if bf16:
            if not getattr(ext, "bf16_enabled", False):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            capacity = int(
                ext.bf16_buffer_size(
                    num_max_tokens_per_rank,
                    hidden,
                    intermediate_hidden,
                    num_topk,
                    size,
                    num_experts // size,
                    max_recv_tokens,
                    need_grad,
                )
            )
        else:
            if not getattr(ext, "quantized_enabled", True):
                raise RuntimeError("Install a wheel built with DEEPEP_BUILD_MEGAMOE=ON")
            if mte_capable:
                req_opt = route_weight_before_quant or variable_token_counts
                try:
                    mte_symm_bytes = int(
                        ext.buffer_size(size, num_experts // size, num_max_tokens_per_rank, num_topk, hidden, req_opt,
                                        **({"is_a4w4": True} if mma_type == "fp4xfp4" else {}),
                                        **({"early_reduce": True} if early_reduce else {}))
                    )
                except RuntimeError:
                    if not urma_capable:
                        raise
                    lo, hi, best_tok, best_bytes = 1, num_max_tokens_per_rank, 0, 0
                    while lo <= hi:
                        mid = (lo + hi) // 2
                        try:
                            b_mid = int(ext.buffer_size(size, num_experts // size, mid, num_topk, hidden, req_opt))
                            best_tok, best_bytes = mid, b_mid
                            lo = mid + 1
                        except RuntimeError:
                            hi = mid - 1
                    mte_max_tokens = best_tok
                    mte_symm_bytes = best_bytes
                    if mte_max_tokens == 0:
                        mte_capable = False
            if urma_capable:
                urma_symm_bytes = int(
                    ext.buffer_size(
                        size,
                        num_experts // size,
                        num_max_tokens_per_rank,
                        num_topk,
                        hidden,
                        False,
                        "urma",
                        route_weight_before_quant,
                    )
                )
            if ht_a4:
                from .ht_a4 import HT_LAYOUT, HtA4

                # The first window retains the original plan and clock mailbox.
                alignment = 2 << 20
                mte_symm_bytes = (mte_symm_bytes + alignment - 1) // alignment * alignment
            capacity = mte_symm_bytes + urma_symm_bytes + (HT_LAYOUT["capacity"] if ht_a4 else 0)
        self._ht_a4 = None
        self._ht_a4_active = False
        self._lock = threading.Lock()
        self._device = torch.device(f"npu:{npu_api().current_device()}")
        self._plan = self._plan_bs = None
        self._plans_by_key = {}
        self._retained_replay_bs = set()
        self._shared_workspace = None
        self._mte_context = None
        self._session_backend = session_backend
        self._mte_capable = mte_capable
        self._mte_max_tokens = mte_max_tokens
        self._urma_capable = urma_capable
        self._urma_clos = urma_clos
        self._mte_symm_bytes = mte_symm_bytes
        self._urma_symm_bytes = urma_symm_bytes
        self.group, self.num_experts = group, num_experts
        self.num_max_tokens_per_rank, self.num_topk = num_max_tokens_per_rank, num_topk
        self.hidden, self.intermediate_hidden = hidden, intermediate_hidden
        self.num_shared_experts, self.mma_type = num_shared_experts, mma_type
        self.route_weight_before_quant = route_weight_before_quant
        self.variable_token_counts = variable_token_counts
        self.ranks_per_node = ranks_per_node
        self.save_dispatched_x = save_dispatched_x
        self.dispatch_rebuilder = None
        self.need_grad, self.gmm1_save_type = need_grad, gmm1_save_type
        self.max_recv_tokens = max_recv_tokens
        self._plan_key = None
        self._graph_plans = {}
        self.x = self.x_sf = self.topk_idx = self.topk_weights = None
        error = None
        try:
            self.allocate_inputs()
            if not bf16 and not urma_capable and hasattr(ext, "max_workspace_bytes"):
                ws_bytes = int(
                    ext.max_workspace_bytes(
                        hidden,
                        intermediate_hidden,
                        num_topk,
                        num_experts // size,
                        size,
                        num_max_tokens_per_rank,
                        mma_type in ("fp8xfp4", "fp4xfp4"),
                        num_shared_experts,
                        ranks_per_node,
                        route_weight_before_quant,
                        variable_token_counts,
                        False,
                        0,
                        **({"is_a4w4": True} if mma_type == "fp4xfp4" else {}),
                        **({"a4_mte_schedule": a4_mte_schedule} if a4_mte_schedule else {}),
                        **({"hybrid_schedule": hybrid_schedule} if hybrid_schedule else {}),
                    )
                )
                if ws_bytes > 0:
                    self._shared_workspace = torch.empty((ws_bytes,), dtype=torch.uint8, device=self._device)
        except Exception as failure:
            error = str(failure)
        # 输入分配失败先通知所有 rank，再进入 SHMEM，避免其他 rank 已在建链等待。
        collective_check(group, "input allocation", error)
        runtime_kwargs = dict(bf16=bf16, debug_collectives=debug_collectives)
        if session_backend != "mte":
            runtime_kwargs["backend"] = session_backend
        self._wave_groups = wave_groups
        self._dispatch_slots = dispatch_slots
        self._a4_mte_schedule = a4_mte_schedule
        self._hybrid_schedule = hybrid_schedule
        self.early_reduce = early_reduce
        self.peer_queues_reserved = peer_put
        # CTP owns its queue pairs. Keep SHMEM for clock exchange only.
        self._ll_a8 = None
        if self._ll_view:
            return  # The mixed owner partitions one shared heap after all sizes are known.
        if peer_put and not hybrid_ll:
            runtime_kwargs["backend"] = "hybrid"
        self._runtime = _MegaRuntime(group, capacity, timeout, **runtime_kwargs)
        if hybrid_ll:
            from .ll_a8 import LlA8
            try:
                self._ll_a8 = LlA8(self, ext)
            except BaseException:
                self._runtime.close()
                raise
        if early_reduce or ht_a4:
            error = None
            try:
                address = require_native("MegaMoE").megamoe_workspace_address(self._runtime.native)
                if ht_a4:
                    self._ht_a4 = HtA4(self, ext, address + mte_symm_bytes)
                    self._ht_a4_active = True
                else:
                    ext._init_combine_banks(address, capacity, size, num_experts // size,
                                            num_max_tokens_per_rank, mma_type == "fp4xfp4")
            except Exception as failure:
                error = str(failure) or type(failure).__name__
            try:
                collective_check(group, "initialize BF16 combine banks", error)
                if ht_a4:
                    self._runtime.barrier()
            except BaseException:
                # A failed constructor leaves nobody to call destroy(). Every
                # rank sees the same failure and must release the session.
                self._runtime.close()
                raise
        if bf16:
            self._runtime.barrier()

    def mhc_outputs(self, num_tokens, *, use_a4=None):
        """Borrow direct MegaMHC output views for the next routed and shared call."""
        from .mhc import mhc_outputs
        return mhc_outputs(self, num_tokens, use_a4=use_a4)

    def quantize_mhc_input(self, y_bf16):
        """Quantize a common normalized BF16 source into independent buffered MX inputs."""
        from .mhc import quantize_mhc_input
        return quantize_mhc_input(self, y_bf16)

    def allocate_inputs(self):
        """Legacy idempotent helper. Inputs are already allocated by the constructor."""
        import torch

        if hasattr(self, "_runtime"):
            self._runtime.ensure_alive()
        if self.x is not None:
            return self
        self.x = torch.empty(
            (self.num_max_tokens_per_rank, self.hidden),
            dtype=torch.bfloat16 if self.mma_type == "bf16xbf16" else torch.float8_e4m3fn,
            device=self._device,
        )
        self.x_sf = (
            None
            if self.mma_type == "bf16xbf16"
            else torch.empty(
                (self.num_max_tokens_per_rank, self.hidden // 32), dtype=torch.float8_e8m0fnu, device=self._device
            )
        )
        self.x_fp4 = self.x_fp4_sf = None
        if self.mma_type == "fp4xfp4":
            self.x_fp4 = torch.empty((self.num_max_tokens_per_rank, self.hidden // 2),
                                     device=self._device, dtype=torch.uint8)
            self.x_fp4_sf = torch.empty((self.num_max_tokens_per_rank, self.hidden // 32),
                                        device=self._device, dtype=torch.float8_e8m0fnu)
        self.topk_idx = torch.empty(
            (self.num_max_tokens_per_rank, self.num_topk), dtype=torch.int32, device=self._device
        )
        self.topk_weights = torch.empty_like(self.topk_idx, dtype=torch.float32)
        return self

    def _prepare(
        self,
        bs,
        limit=0.0,
        save_type=None,
        *,
        capturing=None,
        call_backend=None,
        shared_mode=None,
        force_s0_mte=False,
        shared_intermediate=0,
    ):
        integer("BS", bs, 1, self.num_max_tokens_per_rank)
        if self.mma_type == "bf16xbf16":
            from ._bf16 import prepare_plan, validate_buffer_inputs

            validate_buffer_inputs(self, bs)
            return prepare_plan(self, bs, limit, save_type)
        if capturing is None:
            capturing = self._stream_is_capturing()
        if call_backend is None:
            from .backend import select_call_backend

            call_backend = select_call_backend(self, bs)
        if call_backend == "urma":
            import os

            raw_urma_clos = os.environ.get("DEEPEP_MEGAMOE_URMA_CLOS", "").strip()
            if raw_urma_clos not in ("", "0", "1") or (raw_urma_clos == "1") != getattr(self, "_urma_clos", False):
                raise ValueError("DEEPEP_MEGAMOE_URMA_CLOS changed after SymmBuffer initialization")
        plan_key = (bs, call_backend, force_s0_mte)
        default_key = call_backend == "mte" and not force_s0_mte
        if self._plan_key == plan_key and self._plan is not None:
            if capturing:
                if getattr(self._plan, "compute_replay_enabled", False):
                    raise RuntimeError("Compute replay cannot run during graph capture")
                if default_key:
                    self._graph_plans[bs] = self._plan
            if call_backend == "urma" and not capturing and hasattr(self._plan, "warmup_jit"):
                modes = (
                    (shared_mode,) if shared_mode is not None else ((0, 1, 2) if self.num_shared_experts > 0 else (0,))
                )
                for m in modes:
                    self._plan.warmup_jit(m)
            return
        previous = self._plan
        plan = self._graph_plans.get(bs) if default_key else None
        if plan is None:
            plan = self._plans_by_key.get(plan_key)
        if plan is None:
            ext = _extension()
            if (
                self._urma_capable
                and call_backend == "mte"
                and hasattr(ext, "max_workspace_bytes")
                and self._plan_bs not in self._retained_replay_bs
            ):
                needed_shared_ws = int(
                    ext.max_workspace_bytes(
                        self.hidden,
                        self.intermediate_hidden,
                        self.num_topk,
                        self.num_experts // self.group.size(),
                        self.group.size(),
                        self.num_max_tokens_per_rank,
                        self.mma_type in ("fp8xfp4", "fp4xfp4"),
                        self.num_shared_experts,
                        self.ranks_per_node,
                        self.route_weight_before_quant,
                        self.variable_token_counts,
                        True,
                        shared_intermediate,
                        True,
                    )
                )
                if needed_shared_ws > 0 and (
                    self._shared_workspace is None or self._shared_workspace.numel() < needed_shared_ws
                ):
                    import torch

                    self._shared_workspace = torch.empty((needed_shared_ws,), dtype=torch.uint8, device=self._device)
            workspace_hint = None
            if self._shared_workspace is not None and self._plan_bs not in self._retained_replay_bs:
                workspace_hint = self._shared_workspace
            elif previous is not None and self._plan_bs not in self._retained_replay_bs:
                workspace_hint = previous.workspace_tensor
            runtime = self._runtime
            base_address = require_native("MegaMoE").megamoe_workspace_address(runtime.native)
            if call_backend == "urma":
                symm_addr = base_address + self._mte_symm_bytes
                symm_bytes = self._urma_symm_bytes
                plan_max_tokens = self.num_max_tokens_per_rank
            else:
                symm_addr = base_address + self._ll_heap_offset
                symm_bytes = (self._mte_symm_bytes if self._ll_view or self._urma_capable or self._ht_a4 is not None
                              else runtime.native.capacity)
                plan_max_tokens = min(
                    self.num_max_tokens_per_rank, getattr(self, "_mte_max_tokens", self.num_max_tokens_per_rank)
                )
            extra_kwargs = {}
            wave_groups = self._wave_groups
            if (not wave_groups and bs == 1024 and self._a4_mte_schedule == 4
                    and self.group.size() == 8 and self.num_experts == 384):
                # 14 experts produce 126 paired tiles, close to four full AIC rounds.
                wave_groups = 14
            if wave_groups or self._dispatch_slots:
                extra_kwargs.update(wave_groups=wave_groups, dispatch_slots=self._dispatch_slots)
            if self._hybrid_schedule:
                extra_kwargs["hybrid_schedule"] = self._hybrid_schedule
            if self._a4_mte_schedule:
                extra_kwargs["a4_mte_schedule"] = self._a4_mte_schedule
            if self.early_reduce:
                extra_kwargs["early_reduce"] = True
            if self.peer_queues_reserved and self._ll_a8 is None and bs <= 1024:
                extra_kwargs["peer_put"] = True
            if self.mma_type == "fp4xfp4":
                extra_kwargs["is_a4w4"] = True
            if call_backend != "mte":
                extra_kwargs["backend"] = call_backend
                if shared_intermediate > 0:
                    extra_kwargs["shared_intermediate"] = shared_intermediate
            if call_backend == "mte" and self._mte_context is not None:
                extra_kwargs["context_hint"] = self._mte_context
            if force_s0_mte:
                # Match the group's input protocol even when BF16 shared math runs in Torch.
                extra_kwargs["external_shared_experts"] = self.num_shared_experts
            effective_shared = 0 if force_s0_mte else self.num_shared_experts
            plan = ext.Plan(
                self.x[:bs],
                self.intermediate_hidden,
                self.num_topk,
                self.num_experts // self.group.size(),
                self.group.size(),
                plan_max_tokens,
                self.mma_type in ("fp8xfp4", "fp4xfp4"),
                effective_shared,
                self.ranks_per_node,
                ext.ffts_config(),
                symm_addr,
                symm_bytes,
                -1,
                self.route_weight_before_quant,
                self.variable_token_counts,
                workspace_hint,
                **extra_kwargs,
            )
            plan_ws = getattr(plan, "workspace_tensor", None)
            if (
                self._urma_capable
                and plan_ws is not None
                and hasattr(plan_ws, "numel")
                and self._plan_bs not in self._retained_replay_bs
                and (self._shared_workspace is None or plan_ws.numel() > self._shared_workspace.numel())
            ):
                self._shared_workspace = plan_ws
            if call_backend == "mte" and self._mte_context is None and hasattr(plan, "context_tensor"):
                self._mte_context = plan.context_tensor
            self._plans_by_key[plan_key] = plan
        if call_backend == "urma" and not capturing and hasattr(plan, "warmup_jit"):
            modes = (shared_mode,) if shared_mode is not None else ((0, 1, 2) if self.num_shared_experts > 0 else (0,))
            for m in modes:
                plan.warmup_jit(m)
        if previous is not None:
            previous.disable_compute_replay()
        self._plan, self._plan_bs, self._plan_key = plan, bs, plan_key
        if capturing and default_key:
            self._graph_plans[bs] = self._plan

    def prepare(self, bs: int) -> SymmBuffer:
        """Collectively prepare/reuse one BS before timing; all ranks must call together."""
        error = None
        with self._lock:
            try:
                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
            except Exception as failure:
                error = str(failure)
            signature = (self.mma_type, bs) if self._ll_view else bs
            collective_check(self.group, "prepare", error, None if self.variable_token_counts else signature)
            try:
                runtime = self._runtime
                if self.mma_type == "bf16xbf16":
                    runtime.use_bf16_caller_stream()
                    self._prepare(bs)
                else:
                    runtime.stream.wait_stream(npu_api().current_stream(runtime.device))
                    with npu_api().stream(runtime.stream):
                        self._prepare(bs)
            except Exception as failure:
                error = str(failure)
            stage = "prepare complete" if self.variable_token_counts else f"prepare BS={bs}"
            collective_check(self.group, stage, error)
        return self

    @staticmethod
    def _stream_is_capturing():
        return bool(getattr(npu_api(), "is_current_stream_capturing", lambda: False)())

    def retain_prepared_plan(self):
        """Keep a prepared quantized plan alive for graph replay on its work stream."""
        with self._lock:
            self._runtime.ensure_alive()
            if self._ll_a8 is not None:
                raise RuntimeError("The LL transport does not support compute replay")
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Prepare a quantized MegaMoE plan before retaining it")
            retained_ws = getattr(self._plan, "workspace_tensor", None)
            if retained_ws is not None:
                if self._shared_workspace is retained_ws:
                    self._shared_workspace = None
                for k in [
                    k
                    for k, p in self._plans_by_key.items()
                    if p is not self._plan and getattr(p, "workspace_tensor", None) is retained_ws
                ]:
                    del self._plans_by_key[k]
            self._graph_plans[self._plan_bs] = self._plan
            self._retained_replay_bs.add(self._plan_bs)

    def enable_compute_replay(self):
        """Replay local expert compute using a priming forward's dispatch data."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a quantized plan and a priming forward")
            if self._stream_is_capturing():
                raise RuntimeError("Compute replay cannot be enabled during graph capture")
            self._plan.enable_compute_replay()

    def disable_compute_replay(self):
        """Restore complete forwards and require a new one before re-enabling replay."""
        with self._lock:
            self._runtime.ensure_alive()
            if self.mma_type == "bf16xbf16" or self._plan is None:
                raise RuntimeError("Compute replay requires a prepared quantized plan")
            self._plan.disable_compute_replay()

    @property
    def workspace_bytes(self) -> int:
        """Prepared local scratch only; excludes symmetric heap, inputs and weights."""
        return self._plan.workspace_bytes if self._plan is not None else 0

    @property
    def symmetric_buffer_bytes(self) -> int:
        extra = self._ll_a8.transport.buffer.numel() if self._ll_a8 is not None else 0
        return self._runtime.native.capacity + extra

    @property
    def last_launched_backend(self) -> str:
        if self._ll_a8 is not None and self._ll_a8.packed is not None:
            return "hybrid_ll"
        if self._ht_a4_active and self._ht_a4.packed is not None:
            return "mte_optimized"
        if self._plan is None or not hasattr(self._plan, "last_launched_backend"):
            return ""
        return self._plan.last_launched_backend

    @property
    def flash_schedule(self):
        if self._ll_a8 is not None:
            return dict(peer_put=1, combine_banks=2, combine_bank_bytes=60 << 20,
                        routed_bits=4 if self.mma_type == "fp4xfp4" else 8,
                        hybrid_schedule=0, hybrid_effective=0, hybrid_leading=0, hybrid_progress=0,
                        hybrid_ll=1, ctp_owners=32, ctp_planes=2)
        return dict(getattr(self._plan, "flash_schedule", {}))

    @property
    def routed_mode(self) -> str:
        """Read the native plan selection, including the packed ND specialization."""
        if self._plan is None:
            raise RuntimeError("Call prepare before querying the routed mode")
        if self.mma_type == "fp8xfp8":
            return "a8w8"
        if self.mma_type == "bf16xbf16":
            return "bf16"
        return "a4w4" if getattr(self._plan, "is_a4w4", False) else "a8w4"

    @property
    def timer_enabled(self) -> bool:
        return bool(_extension().timer_enabled and self.mma_type in ("fp8xfp4", "fp4xfp4"))

    def allocate_timer(self, *, bs: int | None = None) -> Tensor:
        """Fresh zeroed device trace; pass only to a separate diagnostic invocation."""
        import torch

        self._runtime.ensure_alive()
        if not self.timer_enabled:
            raise RuntimeError("W4A8 timer requires DEEPEP_MEGAMOE_TIMER=ON")
        ext = _extension()
        if hasattr(ext, "allocate_timer"):
            from .backend import select_call_backend

            target_bs = (
                bs if bs is not None else (self._plan_bs if self._plan_bs is not None else self.num_max_tokens_per_rank)
            )
            backend = select_call_backend(self, target_bs)
            return ext.allocate_timer(self.x, backend=backend)
        return torch.zeros(ext.timer_numel, dtype=torch.int64, device=self._device)

    def validate_inputs(self, bs: int, *, x: Tensor | None = None) -> None:
        """Collective, synchronizing routing scan. Run after filling inputs, outside timing."""
        if self.mma_type == "bf16xbf16":
            error = None
            try:
                from ._bf16 import validate_buffer_inputs

                self._runtime.ensure_alive()
                integer("BS", bs, 1, self.num_max_tokens_per_rank)
                if x is not None:
                    raise ValueError("Assign the original BF16 input to sym_buffer.x")
                validate_buffer_inputs(self, bs)
                check_routing(
                    self.topk_idx[:bs].cpu().tolist(),
                    self.topk_weights[:bs].cpu().tolist(),
                    self.num_experts,
                    self.num_topk,
                )
            except Exception as failure:
                error = str(failure)
            collective_check(self.group, "input preflight", error, bs)
            return
        error = None
        try:
            import torch

            self._runtime.ensure_alive()
            integer("BS", bs, 1, self.num_max_tokens_per_rank)
            for name, tensor, dtype, shape in (
                ("topk_idx", self.topk_idx, torch.int32, (self.num_max_tokens_per_rank, self.num_topk)),
                ("topk_weights", self.topk_weights, torch.float32, (self.num_max_tokens_per_rank, self.num_topk)),
            ):
                if tensor.device != self._device or tensor.dtype != dtype or tuple(tensor.shape) != shape:
                    raise ValueError(f"{name} must retain its buffer dtype/device/shape")
            if self.mma_type == "fp4xfp4":
                if x is not None:
                    raise ValueError("Native A4W4 requires buffered packed input")
                for value, dtype, width in ((self.x_fp4, torch.uint8, self.hidden // 2),
                                             (self.x_fp4_sf, torch.float8_e8m0fnu, self.hidden // 32)):
                    if (value.device != self._device or value.dtype != dtype or not value.is_contiguous()
                            or tuple(value.shape) != (self.num_max_tokens_per_rank, width)):
                        raise ValueError("Invalid packed FP4 input or scale")
            if x is None:
                for name, tensor, dtype, shape in (
                    ("x", self.x, torch.float8_e4m3fn, (self.num_max_tokens_per_rank, self.hidden)),
                    ("x_sf", self.x_sf, torch.float8_e8m0fnu, (self.num_max_tokens_per_rank, self.hidden // 32)),
                ):
                    if (
                        tensor.device != self._device
                        or tensor.dtype != dtype
                        or tuple(tensor.shape) != shape
                        or not tensor.is_contiguous()
                    ):
                        raise ValueError(f"{name} must retain its buffer dtype/device/contiguous shape")
            if x is not None and (
                x.dtype != torch.bfloat16 or x.device != self._device or tuple(x.shape) != (bs, self.hidden)
            ):
                raise ValueError("x override must be BF16 [BS,H] on the buffer device")
            check_routing(
                self.topk_idx[:bs].cpu().tolist(),
                self.topk_weights[:bs].cpu().tolist(),
                self.num_experts,
                self.num_topk,
                allow_invalid=self.variable_token_counts,
            )
        except Exception as failure:
            error = str(failure)
        collective_check(
            self.group, "input preflight", error, (None if self.variable_token_counts else bs, x is not None)
        )

    def _check_ready(self):
        self._runtime.ensure_alive()

    def destroy(self):
        with self._lock:
            seen = set()
            plans = []
            if self._plan is not None:
                plans.append(self._plan)
            if hasattr(self, "_plans_by_key"):
                plans.extend(self._plans_by_key.values())
            if hasattr(self, "_graph_plans"):
                plans.extend(self._graph_plans.values())
            for p in plans:
                if id(p) not in seen:
                    seen.add(id(p))
                    if hasattr(p, "release_urma_channels"):
                        p.release_urma_channels()
            self._clear_layer_resources()

    def _clear_layer_resources(self):
        self._plan = self._plan_bs = self._plan_key = None
        if hasattr(self, "_plans_by_key"):
            self._plans_by_key.clear()
        if hasattr(self, "_retained_replay_bs"):
            self._retained_replay_bs.clear()
        if hasattr(self, "_graph_plans"):
            self._graph_plans.clear()
        if not self._ll_view:
            self._runtime.close()
        self._ll_a8 = None
        self._ht_a4 = None
        self._ht_a4_active = False
        self._shared_workspace = None
        self._mte_context = None
        self.x = self.x_sf = self.x_fp4 = self.x_fp4_sf = self.topk_idx = self.topk_weights = None

    def __del__(self):
        warn_unclosed(self)


def _interleave_gate_up_128(tensor):
    """Permute the N axis of raw [E, 2I, ...] storage without numeric conversion."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, 2, columns // 256, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )


class _RoutedWeightPair(tuple):
    """Tag a single prepared weight/scale layout without retaining raw tensors."""

    _legacy_preparation_lock = threading.Lock()

    def __new__(cls, standard, planar=None, *, tiled=False, fused=True, allow_legacy_fallback=False):
        value = super().__new__(cls, standard)
        value._planar = planar
        value.tiled = tiled
        value.fused = fused
        value._versions = tuple(t._version for t in value.tensors())
        value._allow_legacy_fallback = allow_legacy_fallback
        value._legacy_layouts = None
        return value

    def tensors(self):
        return (*self, *(self._planar or ()))

    def select(self, fused):
        if tuple(t._version for t in self.tensors()) != self._versions:
            raise ValueError("Prepared routed weights/scales were modified in-place; transform raw ND weights again")
        if self.fused is None or fused == self.fused:
            return tuple(self)
        if not fused and self._planar is not None:
            return self._planar
        if self.tiled:
            return tuple(self)
        raise ValueError("Prepare the legacy routed GMM1 layout for the actual BS")

    def select_legacy(self, fused, stream, *, capturing):
        if not self._allow_legacy_fallback:
            raise ValueError('This call requires routed weights prepared with layout="auto" or layout="legacy"')
        layout = fused if self.fused is not None else None
        layouts = self._legacy_layouts
        prepared = layouts.get(layout) if layouts is not None else None
        if prepared is not None:
            return prepared.select(fused)
        if capturing:
            raise RuntimeError("Prepare the FP4 shared legacy weight layouts before graph capture")
        with self._legacy_preparation_lock:
            layouts = self._legacy_layouts
            prepared = layouts.get(layout) if layouts is not None else None
            if prepared is None:
                prepared = self._prepare_legacy(layout, stream)
                if layouts is None:
                    self._legacy_layouts = {layout: prepared}
                else:
                    layouts[layout] = prepared
        return prepared.select(fused)

    def _prepare_legacy(self, fused, stream):
        import torch
        import torch_npu

        with torch.inference_mode(False):
            weight, scale = self
            weight = _untile_fp4_weight(torch_npu.npu_format_cast(weight, 2))
            experts, columns, pairs, _ = scale.shape
            scale = (
                scale.view(torch.uint8)
                .reshape((experts, columns // 256, pairs, 256, 2))
                .transpose(2, 3)
                .contiguous()
                .reshape(scale.shape)
            )
            if fused is False:
                weight = _deinterleave_gate_up_128(weight)
                scale = _deinterleave_gate_up_128(scale)
            weight = _cast_fp4_nz(weight)
            _check_fp4_weight_format(weight, "legacy routed weights")
            prepared = _RoutedWeightPair((weight, scale.view(torch.float8_e8m0fnu)), fused=fused)
        # Other buffers can share this pair and submit on different streams.
        # Publish only after preparation finishes so cached launches need no wait.
        stream.synchronize()
        return prepared


def _cast_fp4_nz(weight):
    import torch
    import torch_npu

    return torch_npu.npu_format_cast(
        weight, 29, customize_dtype=torch.float8_e4m3fn, input_dtype=torch_npu.float4_e2m1fn_x2
    )


def _pack_weight_scale_blocks(scale):
    """Reorder E8M0 scale pairs within each N256 block."""
    import torch

    experts, columns, pairs, two = scale.shape
    if columns % 256 or two != 2:
        raise ValueError("Blocked FP4 scales require N divisible by 256 and two E8M0 values per pair")
    raw = scale.view(torch.uint8).reshape((experts, columns // 256, 256, pairs, 2))
    return raw.transpose(2, 3).contiguous().reshape(scale.shape).view(torch.float8_e8m0fnu)


def _tilepack_fp4_for_nz_cast(weight):
    """Invert the NZ cast's transpose to materialize K512/N256 tiles, including K tails."""
    import torch

    experts, columns, half_k = weight.shape
    if columns % 256 or half_k % 32:
        raise ValueError("FP4 tile-packing requires N divisible by 256 and K divisible by 64")
    source = weight.reshape((experts, columns // 256, 2, 128, half_k))
    blocks = []
    for begin in range(0, half_k, 256):
        width = min(256, half_k - begin)
        tile = source[..., begin : begin + width].reshape((experts, columns // 256, 2, 128, width // 16, 16))
        blocks.append(tile.permute(0, 1, 2, 4, 3, 5).contiguous().reshape((experts, columns // 256, 256 * width)))
    physical = torch.cat(blocks, dim=2)
    return physical.reshape((experts, half_k // 16, columns, 16)).permute(0, 2, 1, 3).contiguous().reshape(weight.shape)


def _untile_fp4_weight(weight):
    """Undo tile-packing after the packed FP4 NZ tensor has been cast to ND."""
    import torch

    experts, columns, half_k = weight.shape
    physical = (
        weight.reshape((experts, columns, half_k // 16, 16))
        .permute(0, 2, 1, 3)
        .contiguous()
        .reshape((experts, columns // 256, 256 * half_k))
    )
    blocks = []
    for begin in range(0, half_k, 256):
        width = min(256, half_k - begin)
        tile = physical[..., begin * 256 : (begin + width) * 256].reshape(
            (experts, columns // 256, 2, width // 16, 128, 16)
        )
        blocks.append(tile.permute(0, 1, 2, 4, 3, 5).contiguous().reshape((experts, columns, width)))
    return torch.cat(blocks, dim=2)


def _deinterleave_gate_up_128(tensor):
    """Restore the planar [gate | up] column order."""
    experts, columns, *tail = tensor.shape
    return (
        tensor.reshape((experts, columns // 256, 2, 128, *tail))
        .transpose(1, 2)
        .contiguous()
        .reshape((experts, columns, *tail))
    )


class _NativeNDPair(tuple):
    """Planar GMM weights. Keep them distinguishable from packed NZ weights."""


def _native_nd_pair(pair, shared):
    import torch
    import torch_npu

    weight, scale = _pair(pair, "A4W4 ND projection")
    dtype = torch.float8_e4m3fn if shared else torch.uint8
    if weight.ndim != 3 or weight.dtype != dtype or scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("Expected ND packed FP4 routed or FP8 shared weights with E8M0 scales")
    # torch_npu can label a contiguous [E,N,K/64,2] upload as NCHW.
    # Cast the underlying bytes before reinterpreting the E8M0 exponents.
    if scale.ndim == 4 and scale.is_contiguous() and torch_npu.get_npu_format(scale) == 0:
        scale = torch_npu.npu_format_cast(scale.view(torch.uint8), 2).view(torch.float8_e8m0fnu)
    if any(not t.is_contiguous() or torch_npu.get_npu_format(t) != 2 for t in (weight, scale)):
        raise ValueError("Native ND weights and scales must be contiguous ND tensors")
    e, n, width = weight.shape
    k = width if shared else width * 2
    if k % 64 or tuple(scale.shape) not in ((e, n, k // 32), (e, n, k // 64, 2)):
        raise ValueError("Native ND scales must have one E8M0 value per 32 logical channels")
    return _NativeNDPair((weight, scale.reshape((e, n, k // 64, 2))))


def transform_weights_for_mega_moe(
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    activation: str = "swiglu",
    *,
    shared: bool = False,
    keep_planar: bool = True,
    layout: str = "auto",
    legacy_batch_size: int = 256,
) -> tuple[WeightPair, WeightPair]:
    """Prepare raw ND weights and retain the planar GMM1 layout by default.

    Routed FP4 uses the GitCode tiled NZ layout for supported dimensions at every
    batch size. For the upstream compatibility kernel, request layout="legacy"
    and pass its actual BS to select the GMM1 layout. When preparing fused GMM1
    weights, keep_planar retains the planar alternative. Set keep_planar=False
    to retain only the selected layout. With layout="auto" and packed FP4 shared
    weights, the first forward for each needed layout also caches a legacy
    projection. Prime those layouts before graph capture.
    """
    import torch
    import torch_npu

    if activation not in ("swiglu", "swiglu_soft_clamp"):
        raise NotImplementedError(f"Unsupported activation: {activation}")
    if layout == "a4w4_nd":
        return _native_nd_pair(l1_weights, shared), _native_nd_pair(l2_weights, shared)
    if layout not in ("auto", "tiled", "legacy") or type(keep_planar) is not bool:
        raise ValueError("layout must be auto, tiled or legacy and keep_planar must be bool")
    integer("legacy_batch_size", legacy_batch_size, 1, 65536)
    from .weights import _expert_group, prepare_weights_for_mega_moe

    if _expert_group(l1_weights) is not None or _expert_group(l2_weights) is not None:
        owner = prepare_weights_for_mega_moe(l1_weights, l2_weights, shared=shared)
        return owner.l1, owner.l2

    real_torch = hasattr(torch, "Tensor") and isinstance(getattr(torch, "Tensor", None), type)
    if real_torch:

        def _maybe_bf16(v):
            if isinstance(v, torch.Tensor):
                return v, None
            if isinstance(v, tuple) and len(v) == 2 and v[1] is None and isinstance(v[0], torch.Tensor):
                return v[0], None
            return None

        b1, b2 = _maybe_bf16(l1_weights), _maybe_bf16(l2_weights)
        if b1 is not None or b2 is not None:
            if b1 is None or b2 is None:
                raise ValueError("Both projections must have the same weight dtype")
            w1_bf, w2_bf = b1[0], b2[0]
            if w1_bf.dtype != torch.bfloat16 or w2_bf.dtype != torch.bfloat16:
                raise ValueError("Bare weights without scales must be BF16 shared expert weights")
            if w1_bf.ndim != w2_bf.ndim or w1_bf.ndim not in (2, 3) or (w1_bf.ndim == 3 and w1_bf.shape[0] != 1):
                raise ValueError("BF16 shared weights must be 2D [N, K] or 3D [1, N, K]")
            if w1_bf.device.type != "npu" or w2_bf.device != w1_bf.device:
                raise ValueError("Move BF16 shared weights to the same NPU before preparing")
            return (w1_bf.contiguous(), None), (w2_bf.contiguous(), None)

    w1_raw, s1_raw = _pair(l1_weights, "l1_weights")
    w2_raw, s2_raw = _pair(l2_weights, "l2_weights")
    squeeze_2d_shared = False
    if w1_raw.ndim == 2 and w2_raw.ndim == 2:
        shared = True
        squeeze_2d_shared = True
        l1_weights = (w1_raw.unsqueeze(0), s1_raw.unsqueeze(0))
        l2_weights = (w2_raw.unsqueeze(0), s2_raw.unsqueeze(0))
    raw_weights = (_pair(l1_weights, "l1_weights")[0], _pair(l2_weights, "l2_weights")[0])
    tile_supported = all(w.ndim == 3 and w.shape[1] % 256 == 0 for w in raw_weights)
    tiled = not shared and layout != "legacy" and tile_supported
    if layout == "tiled" and not tiled:
        raise ValueError("Tiled layout requires routed weights with N divisible by 256")
    legacy_fused = legacy_batch_size <= 256

    transformed = []
    for name, value in (("l1_weights", l1_weights), ("l2_weights", l2_weights)):
        weight, scale = _pair(value, name)
        if weight.device.type != "npu" or scale.device != weight.device:
            raise ValueError("Move weights and scales to the same NPU before preparing")
        if weight.ndim != 3:
            raise ValueError(f"{name}: weights must be [E,N,K] or packed [E,N,K/2]")
        if weight.dtype in {torch.int8, torch.uint8} and torch_npu.get_npu_format(weight) in (29, 50):
            raise ValueError(f"{name}: prepare from raw ND weights, not already converted NZ weights")
        if weight.dtype == torch.int8:
            weight = weight.view(torch.uint8)
        if weight.dtype not in {torch.uint8, torch.float8_e4m3fn}:
            raise TypeError("Weights must be packed FP4 int8/uint8 or FP8 E4M3")
        k = weight.shape[-1] * (2 if weight.dtype == torch.uint8 else 1)
        expected = (*weight.shape[:2], k // 64, 2)
        if k % 64:
            raise ValueError(f"{name}: K must be divisible by 64")
        int16_dtype = getattr(torch, "int16", object())
        int32_dtype = getattr(torch, "int32", object())
        if scale.dtype == int16_dtype and tuple(scale.shape) == (*weight.shape[:2], k // 64):
            scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
        elif scale.dtype == int32_dtype and tuple(scale.shape) == (*weight.shape[:2], k // 128) and k % 128 == 0:
            scale = scale.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape(expected)
        if scale.dtype != torch.float8_e8m0fnu or tuple(scale.shape) != expected:
            raise ValueError(f"{name}: expected E8M0 scales {expected} or raw packed int32 [E,N,K/128]")
        scale = scale.contiguous()
        if weight.dtype == torch.uint8:
            if not shared:
                is_gmm1 = name == "l1_weights"
                fused = tiled or legacy_fused
                if is_gmm1 and weight.shape[1] % 256:
                    raise ValueError("Routed FP4 GMM1 requires gate/up widths divisible by 128")
                with torch.inference_mode(False):
                    alternate = None
                    raw_nd_weight = weight
                    raw_nd_scale = scale
                    if is_gmm1 and keep_planar and fused:
                        planar_weight = _cast_fp4_nz(_tilepack_fp4_for_nz_cast(weight) if tiled else weight)
                        planar_scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                        _check_fp4_weight_format(planar_weight, name)
                        alternate = (planar_weight, planar_scale)
                    if is_gmm1 and fused:
                        weight = _interleave_gate_up_128(weight)
                        scale = _interleave_gate_up_128(scale.view(torch.uint8)).view(torch.float8_e8m0fnu)
                    pre_urma = None
                    if tiled and layout == "auto" and real_torch:
                        std_fused_w = _cast_fp4_nz(weight)
                        std_fused_s = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                        _check_fp4_weight_format(std_fused_w, name)
                        pre_urma = {
                            (True if is_gmm1 else None): _RoutedWeightPair(
                                (std_fused_w, std_fused_s), fused=True if is_gmm1 else None
                            )
                        }
                        if is_gmm1 and keep_planar:
                            std_planar_w = _cast_fp4_nz(raw_nd_weight)
                            std_planar_s = raw_nd_scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                            _check_fp4_weight_format(std_planar_w, name)
                            pre_urma[False] = _RoutedWeightPair((std_planar_w, std_planar_s), fused=False)
                    if tiled:
                        scale = _pack_weight_scale_blocks(scale)
                        weight = _cast_fp4_nz(_tilepack_fp4_for_nz_cast(weight))
                    else:
                        weight = _cast_fp4_nz(weight)
                        if not is_gmm1 or not fused:
                            scale = scale.view(torch.uint8).clone().view(torch.float8_e8m0fnu)
                    _check_fp4_weight_format(weight, name)
                    pair_obj = _RoutedWeightPair(
                        (weight, scale),
                        alternate,
                        tiled=tiled,
                        fused=fused if is_gmm1 else None,
                        allow_legacy_fallback=tiled and layout == "auto",
                    )
                    if pre_urma is not None:
                        pair_obj._legacy_layouts = pre_urma
                    transformed.append(pair_obj)
                continue
            weight = _cast_fp4_nz(weight)
            _check_fp4_weight_format(weight, name)
        elif shared:
            if torch_npu.get_npu_format(weight) != 2:
                raise ValueError(f"{name}: prepare shared FP8 from raw ND weights")
            weight = torch_npu.npu_format_cast(weight, 29)
            _check_shared_fp8_weight_format(weight, name)
        transformed.append((weight, scale))
    if shared and transformed[0][0].dtype != transformed[1][0].dtype:
        raise TypeError("Shared L1 and L2 weights must use the same dtype")
    if squeeze_2d_shared:
        # Preserve 3D [1, N, K] NZ storage so both 2D and 3D shared callers work zero-copy.
        return tuple(transformed)
    return tuple(transformed)


def mega_moe(
    x,
    topk_idx,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_l1_weights=None,
    shared_l2_weights=None,
    out=None,
    timer=None,
    activation_clamp=None,
):
    """Explicit-input convenience API; prefer fp8_fp4_mega_moe for DeepGEMM-style use.

    x: BF16 [B,H], or (FP8 E4M3 [B,H], E8M0 [B,H/32]).
    FP8 is copied into the original communication record, never dequantized/requantized.
    Routed work uses the prefill scheduler; W4 shared strategy switches at B=256.
    No backward or graph guarantee yet.
    """
    return _run(
        x,
        topk_idx,
        topk_weights,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=out,
        timer=timer,
        activation_clamp=activation_clamp,
        return_counts=True,
    )


def _run(
    x,
    topk_idx,
    topk_weights,
    l1_weights,
    l2_weights,
    sym_buffer,
    *,
    shared_l1_weights=None,
    shared_l2_weights=None,
    out=None,
    timer=None,
    cumulative_stats=None,
    return_counts=False,
    activation_clamp=None,
    soft_clamp=False,
    native_a4=False,
    rms_weight=None,
    rms_eps=1e-6,
):
    import torch

    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    if activation_clamp is not None:
        if (
            isinstance(activation_clamp, bool)
            or not isinstance(activation_clamp, numbers.Real)
            or not math.isfinite(activation_clamp)
            or not 0 < activation_clamp <= 3.4028234663852886e38
        ):
            raise ValueError("activation_clamp must be None or finite positive FP32")
        activation_clamp = float(activation_clamp)
    if soft_clamp:
        if sym_buffer.mma_type != "fp8xfp4":
            raise ValueError("swiglu_soft_clamp requires fp8xfp4")
        if activation_clamp is None:
            raise ValueError("swiglu_soft_clamp requires activation_clamp")
    # The private tiling scalar encodes soft bounds by sign, leaving the device ABI unchanged.
    encoded_clamp = -activation_clamp if soft_clamp else activation_clamp
    from .backend import select_call_backend
    from .weights import WeightHandle

    b = sym_buffer
    if rms_weight is not None:
        if (not b.route_weight_before_quant or b.variable_token_counts or b.hidden != 5120
                or b.num_topk != 6 or b.num_shared_experts > 1 or b._urma_capable or soft_clamp):
            raise ValueError("RMSNorm requires a fixed-length Flash plan with pre-quantization weighting")
        if (rms_weight.dtype != torch.bfloat16 or rms_weight.device != b._device or rms_weight.requires_grad
                or tuple(rms_weight.shape) != (b.hidden,) or not rms_weight.is_contiguous()):
            raise ValueError("rms_weight must be contiguous BF16 [H] on the buffer device")
        if (isinstance(rms_eps, bool) or not isinstance(rms_eps, numbers.Real)
                or not 1.17549435e-38 <= rms_eps <= 3.4028234663852886e38):
            raise ValueError("rms_eps must be finite and positive in FP32")
    if native_a4 != (b.mma_type == "fp4xfp4"):
        raise ValueError("Use fp4_fp4_mega_moe with an fp4xfp4 buffer")
    if native_a4:
        for pair in (l1_weights, l2_weights, shared_l1_weights, shared_l2_weights):
            if pair is not None and not isinstance(pair, _NativeNDPair):
                raise ValueError("A4W4 requires transform_weights_for_mega_moe(..., layout='a4w4_nd')")
    data, scales = _pair(x, "x") if isinstance(x, tuple) else (x, None)
    real_torch = hasattr(torch, "Tensor") and isinstance(getattr(torch, "Tensor", None), type)
    if (
        real_torch
        and scales is not None
        and scales.dtype == torch.int16
        and tuple(scales.shape) == (data.shape[0], b.hidden // 64)
    ):
        scales = (
            scales.contiguous().view(torch.uint8).view(torch.float8_e8m0fnu).reshape((data.shape[0], b.hidden // 32))
        )
    if data.ndim != 2 or not 0 < data.shape[0] <= b.num_max_tokens_per_rank or data.shape[1] != b.hidden:
        raise ValueError("x must be nonempty [BS,H] within the buffer capacity")
    if data.device != b._device:
        raise ValueError("x must be on the buffer's creating device")

    routed_owner = None
    shared_owner = None
    if isinstance(l1_weights, WeightHandle) or isinstance(l2_weights, WeightHandle):
        if (
            not isinstance(l1_weights, WeightHandle)
            or not isinstance(l2_weights, WeightHandle)
            or l1_weights.owner is not l2_weights.owner
            or l1_weights.index != 0
            or l2_weights.index != 1
            or l1_weights.owner.shared
        ):
            raise ValueError("Supply matching routed (owner.l1, owner.l2) WeightHandles")
        routed_owner = l1_weights.owner
        if routed_owner.count != b.num_experts // b.group.size():
            raise ValueError("Routed TensorList expert count differs from buffer local_experts")

    if (shared_l1_weights is None) != (shared_l2_weights is None):
        raise ValueError("Supply both shared weight pairs, or neither")
    if isinstance(shared_l1_weights, WeightHandle) or isinstance(shared_l2_weights, WeightHandle):
        if (
            not isinstance(shared_l1_weights, WeightHandle)
            or not isinstance(shared_l2_weights, WeightHandle)
            or shared_l1_weights.owner is not shared_l2_weights.owner
            or shared_l1_weights.index != 0
            or shared_l2_weights.index != 1
            or not shared_l1_weights.owner.shared
        ):
            raise ValueError("Supply matching shared (owner.l1, owner.l2) WeightHandles")
        shared_owner = shared_l1_weights.owner
        if shared_owner.count != b.num_shared_experts:
            raise ValueError("Shared TensorList expert count differs from buffer num_shared_experts")

    def _unpack_shared(value, name):
        if real_torch and isinstance(value, torch.Tensor):
            return value, None
        if (
            real_torch
            and isinstance(value, tuple)
            and len(value) == 2
            and value[1] is None
            and isinstance(value[0], torch.Tensor)
        ):
            return value[0], None
        return _pair(value, name)

    shared_probe_dtype = None
    if shared_owner is not None:
        p1, _, _ = shared_owner.select_for_call("tiled")
        shared_probe_dtype = p1[0].dtype
    elif shared_l1_weights is not None:
        shared_probe_dtype = _unpack_shared(shared_l1_weights, "shared_l1_weights")[0].dtype

    replay_active = bool(b._plan is not None and getattr(b._plan, "compute_replay_enabled", False))
    call_backend = select_call_backend(b, data.shape[0], shared_dtype=shared_probe_dtype, compute_replay=replay_active)
    urma = call_backend == "urma"
    fused = urma or data.shape[0] <= _extension().small_batch_max_tokens

    routed_table = None
    shared_table = None
    prepared_inputs = (b.x_fp4, b.x_fp4_sf) if native_a4 else ()
    tiled = False

    if routed_owner is not None:
        mode = "fused" if urma else ("tiled" if routed_owner.tiled else ("fused" if fused else "planar"))
        (w1, s1), (w2, s2), routed_table = routed_owner.select_for_call(mode)
        tiled = mode == "tiled" and routed_owner.tiled
    else:
        w1, s1 = _pair(l1_weights, "l1_weights")
        w2, s2 = _pair(l2_weights, "l2_weights")
        if w1.dtype == torch.uint8 and not native_a4:
            tiled = isinstance(l1_weights, _RoutedWeightPair) and l1_weights.tiled
            if tiled != (isinstance(l2_weights, _RoutedWeightPair) and l2_weights.tiled):
                raise ValueError("Prepare both routed FP4 projections with the same layout")
            if isinstance(l1_weights, _RoutedWeightPair):
                prepared_inputs = l1_weights.tensors()
                w1, s1 = l1_weights.select(tiled or fused)
            elif not fused:
                raise ValueError(
                    "Prefill requires a tagged GMM1 layout; call transform_weights_for_mega_moe "
                    "on raw ND weights and keep its returned l1 pair intact"
                )
            if isinstance(l2_weights, _RoutedWeightPair):
                prepared_inputs += l2_weights.tensors()
                w2, s2 = l2_weights.select(True)

    shared = (None, None, None, None)
    if shared_owner is not None:
        (sw1, ss1), (sw2, ss2), shared_table = shared_owner.select_for_call("tiled")
        shared = (sw1, sw2, ss1, ss2)
    elif shared_l1_weights is not None:
        sw1, ss1 = _unpack_shared(shared_l1_weights, "shared_l1_weights")
        sw2, ss2 = _unpack_shared(shared_l2_weights, "shared_l2_weights")
        if sw1.ndim == 2:
            if b.num_shared_experts != 1:
                raise ValueError("2D shared weights require num_shared_experts=1")
            sw1 = sw1.reshape((1, *sw1.shape))
            if ss1 is not None:
                ss1 = ss1.reshape((1, *ss1.shape))
        if sw2.ndim == 2:
            if b.num_shared_experts != 1:
                raise ValueError("2D shared weights require num_shared_experts=1")
            sw2 = sw2.reshape((1, *sw2.shape))
            if ss2 is not None:
                ss2 = ss2.reshape((1, *ss2.shape))
        shared = (sw1, sw2, ss1, ss2)

    expected_experts = 1 if routed_table is not None else b.num_experts // b.group.size()
    expected = (expected_experts, b.intermediate_hidden * 2)
    if tuple(w1.shape[:2]) != expected or tuple(topk_idx.shape) != (data.shape[0], b.num_topk):
        raise ValueError("Weight/routing shapes do not match the buffer configuration")
    expected_shared = 1 if shared_table is not None else b.num_shared_experts
    if shared[0] is not None:
        if shared[0].shape[0] != expected_shared:
            raise ValueError("Shared expert count does not match the buffer configuration")
    elif b.num_shared_experts != 0:
        raise ValueError("Shared expert count does not match the buffer configuration")

    expected_dtype = torch.uint8 if b.mma_type in ("fp8xfp4", "fp4xfp4") else torch.float8_e4m3fn
    if w1.dtype != expected_dtype:
        raise TypeError("Weight dtype differs from buffer mma_type")
    if any(t is not None and t.requires_grad for t in (data, scales, topk_weights, w1, s1, w2, s2, out, *shared)):
        raise NotImplementedError("MegaMoE Beta is inference-only")
    owner_bases = set()
    for owner in (routed_owner, shared_owner):
        if owner is not None:
            owner_bases.update(owner.storage_bases)
    if out is not None and (
        out.untyped_storage().data_ptr() in owner_bases
        or any(
            out.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
            for tensor in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, rms_weight, *shared, *prepared_inputs)
            if tensor is not None
        )
    ):
        raise ValueError("out must not overlap any input or timer storage")
    if urma:
        if topk_idx.dtype not in (torch.int32, torch.int64):
            raise TypeError("URMA topk_idx must be int32 or int64")
    elif topk_idx.dtype != torch.int32:
        raise TypeError("topk_idx must be int32; convert explicitly before timing")
    if w1.dtype == torch.uint8 and not native_a4:
        _check_fp4_weight_format(w1, "l1_weights")
        _check_fp4_weight_format(w2, "l2_weights")

    shared_is_nz = False
    shared_is_bf16 = False
    if shared[0] is not None:
        import torch_npu

        sw1, sw2 = shared[:2]
        if sw1.dtype != sw2.dtype:
            raise TypeError("Shared L1 and L2 weights must use the same dtype")
        if native_a4:
            if sw1.dtype != torch.float8_e4m3fn:
                raise TypeError("Native A4W4 requires A8W8 shared experts")
        elif real_torch and sw1.dtype == torch.bfloat16:
            shared_is_bf16 = True
            if shared[2] is not None or shared[3] is not None:
                raise ValueError("BF16 shared weights must not carry scales")
            if torch_npu.get_npu_format(sw1) != 2 or torch_npu.get_npu_format(sw2) != 2:
                raise ValueError("BF16 shared weights require contiguous ND storage")
        elif urma and sw1.dtype == torch.float8_e4m3fn:
            fmt1, fmt2 = torch_npu.get_npu_format(sw1), torch_npu.get_npu_format(sw2)
            if fmt1 in (29, 51) and fmt2 in (29, 51):
                shared_is_nz = True
            elif fmt1 == 2 and fmt2 == 2 and sw1.is_contiguous() and sw2.is_contiguous():
                shared_is_nz = False
            else:
                raise ValueError("URMA shared FP8 weights require both NZ (29/51) or both contiguous ND (2)")
        else:
            if sw1.dtype not in (torch.uint8, torch.float8_e4m3fn):
                raise TypeError("Shared L1 and L2 weights must use the same dtype, packed FP4 or FP8 E4M3")
            check_format = _check_fp4_weight_format if sw1.dtype == torch.uint8 else _check_shared_fp8_weight_format
            check_format(sw1, "shared_l1_weights")
            check_format(sw2, "shared_l2_weights")

    if cumulative_stats is not None:
        stats = cumulative_stats
        if (
            stats.dtype != torch.int32
            or tuple(stats.shape) != (b.num_experts // b.group.size(),)
            or stats.device != b._device
            or not stats.is_contiguous()
        ):
            raise ValueError("Cumulative stats must be contiguous local-expert int32 on the buffer device")
        if stats.untyped_storage().data_ptr() in owner_bases or any(
            stats.untyped_storage().data_ptr() == t.untyped_storage().data_ptr()
            for t in (data, scales, topk_idx, topk_weights, w1, w2, s1, s2, out, timer, rms_weight, *shared, *prepared_inputs)
            if t is not None
        ):
            raise ValueError("Cumulative stats must not alias inputs, output or timer")

    runtime = b._runtime
    with b._lock:
        runtime.ensure_alive()
        caller = npu_api().current_stream(runtime.device)
        capturing = b._stream_is_capturing()
        runtime.stream.wait_stream(caller)
        # 同一 owner 的调用串行进入专属流，禁止不同流覆盖仍在使用的对称空间。
        with npu_api().stream(runtime.stream):
            urma_shared_mode = 1 if shared_is_bf16 else (2 if shared_is_nz else 0)
            force_s0_mte = (not urma) and shared_is_bf16
            call_shared_i = int(shared[0].shape[1]) // 2 if urma and shared[0] is not None else 0
            b._prepare(
                data.shape[0],
                capturing=capturing,
                call_backend=call_backend,
                shared_mode=urma_shared_mode if urma else None,
                force_s0_mte=force_s0_mte,
                shared_intermediate=call_shared_i,
            )
            b._ht_a4_active = (native_a4 and b._ht_a4 is not None and not urma and not replay_active
                               and rms_weight is None and activation_clamp is not None)
            if b._ll_a8 is not None:
                if ((not native_a4 and not tiled) or routed_owner is not None or shared_owner is not None or shared_is_bf16 or
                        sw1.dtype != torch.float8_e4m3fn or rms_weight is not None or soft_clamp or
                        activation_clamp is None or scales is None or replay_active or urma or
                        any(a.data_ptr() != v.data_ptr() for a, v in zip(
                            (data, scales, topk_idx, topk_weights), b._ll_a8.inputs))):
                    raise ValueError("LL requires buffered MX inputs, prepared W4 weights, A8W8 shared and hard clamp")
                result = b._ll_a8.forward(
                    b, data.shape[0], (w1, s1, w2, s2, sw1, ss1, sw2, ss2),
                    out, timer, encoded_clamp, capturing, return_counts=return_counts,
                )
            elif b._ht_a4_active:
                result = b._ht_a4.forward(
                    b, data.shape[0], (w1, s1, w2, s2, sw1, ss1, sw2, ss2),
                    out, timer, encoded_clamp, capturing,
                )
            elif urma:
                if tiled and routed_owner is None:
                    w1, s1 = l1_weights.select_legacy(True, runtime.stream, capturing=capturing)
                    w2, s2 = l2_weights.select_legacy(True, runtime.stream, capturing=capturing)
                result = b._plan.forward(
                    data,
                    scales,
                    topk_idx,
                    topk_weights,
                    w1,
                    w2,
                    s1,
                    s2,
                    timer,
                    *shared,
                    out,
                    False,
                    encoded_clamp,
                    routed_table,
                    shared_table,
                    shared_is_nz,
                )
            else:
                native_args = ()
                optimized = getattr(b._plan, "optimized_available", False)
                if activation_clamp is not None and not optimized:
                    raise ValueError("Activation clamp requires an optimized MegaMoE plan")
                if (
                    tiled
                    and routed_owner is None
                    and (
                        not optimized or (shared[0] is not None and not force_s0_mte and shared[0].dtype == torch.uint8)
                    )
                ):
                    w1, s1 = l1_weights.select_legacy(fused, runtime.stream, capturing=capturing)
                    w2, s2 = l2_weights.select_legacy(True, runtime.stream, capturing=capturing)
                    legacy_storage = {t.untyped_storage().data_ptr() for t in (w1, s1, w2, s2)}
                    if out is not None and out.untyped_storage().data_ptr() in legacy_storage:
                        raise ValueError("out must not overlap any input or timer storage")
                    if cumulative_stats is not None and cumulative_stats.untyped_storage().data_ptr() in legacy_storage:
                        raise ValueError("Cumulative stats must not alias inputs, output or timer")
                    tiled = False
                elif (
                    tiled
                    and routed_owner is not None
                    and (
                        not optimized or (shared[0] is not None and not force_s0_mte and shared[0].dtype == torch.uint8)
                    )
                ):
                    (w1, s1), (w2, s2), routed_table = routed_owner.select_for_call("fused" if fused else "planar")
                    tiled = False
                use_optimized = optimized and (native_a4 or tiled or w1.dtype == torch.float8_e4m3fn)
                call_shared = (None, None, None, None) if force_s0_mte else shared
                if (b.early_reduce or b._wave_groups or b._dispatch_slots or b._hybrid_schedule) and (not use_optimized or force_s0_mte):
                    raise ValueError("Tuning requires optimized routed weights and FP8 shared experts")
                if native_a4:
                    if not use_optimized or b.routed_mode != "a4w4":
                        raise RuntimeError("Native A4W4 kernel unavailable in the active wheel")
                    bs = data.shape[0]
                    native_args = (True, encoded_clamp, None, None, False, b.x_fp4[:bs], b.x_fp4_sf[:bs])
                elif routed_table is not None or shared_table is not None:
                    native_args = (use_optimized, encoded_clamp, routed_table, shared_table)
                elif use_optimized or activation_clamp is not None:
                    native_args = (use_optimized, encoded_clamp)
                if rms_weight is not None:
                    if not use_optimized or force_s0_mte:
                        raise ValueError("Fused RMSNorm requires optimized weights and A8W8 shared experts")
                    if not native_a4:
                        native_args = (True, encoded_clamp, routed_table, shared_table, False, None, None)
                    native_args += (rms_weight, float(rms_eps))
                result = b._plan.forward(
                    data, scales, topk_idx, topk_weights, w1, w2, s1, s2, timer, *call_shared, out, *native_args
                )
                if force_s0_mte:
                    import torch.nn.functional as F

                    sw1_2d = shared[0][0]
                    sw2_2d = shared[1][0]
                    if scales is None:
                        bf16_in = data
                    else:
                        exp_u32 = scales.view(torch.uint8).to(torch.int32) << 23
                        sf_f32 = exp_u32.view(torch.float32).unsqueeze(-1)
                        x_f32 = data.to(torch.float32).reshape(data.shape[0], -1, 32) * sf_f32
                        bf16_in = x_f32.reshape(data.shape).to(torch.bfloat16)
                    proj1 = torch.matmul(bf16_in, sw1_2d.t()).float()
                    half_i = proj1.shape[1] // 2
                    gate, up = proj1[:, :half_i], proj1[:, half_i:]
                    if soft_clamp:
                        gate, up = (activation_clamp * torch.tanh(proj1 / activation_clamp)).chunk(2, dim=-1)
                    elif activation_clamp is not None:
                        gate = torch.clamp(gate, max=activation_clamp)
                        up = torch.clamp(up, min=-activation_clamp, max=activation_clamp)
                    act = F.silu(gate) * up
                    shared_out = torch.matmul(act.to(torch.bfloat16), sw2_2d.t())
                    result[0].add_(shared_out)
            if cumulative_stats is not None:
                cumulative_stats.add_(result[1])
                cumulative_stats.record_stream(runtime.stream)
        if capturing:
            # Recording a complete forward does not execute its dispatch.
            b._plan.disable_compute_replay()
        caller.wait_stream(runtime.stream)
        for tensor in result:
            tensor.record_stream(caller)
        return result


def fp4_fp4_mega_moe(
    y: Tensor, l1_weights: WeightPair, l2_weights: WeightPair, sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | None = None, shared_l2_weights: WeightPair | None = None,
    cumulative_local_expert_recv_stats: Tensor | None = None, recipe=(1, 1, 32),
    activation="swiglu", activation_clamp=10.0, fast_math=True, *, x=None, timer=None, rms_weight=None, rms_eps=1e-6,
) -> None:
    """Launch both routed GMMs in MXFP4. Shared GMMs consume independent FP8 data."""
    import torch

    if x is not None or recipe != (1, 1, 32) or activation != "swiglu" or fast_math is not True:
        raise ValueError("Native A4W4 requires buffered MX inputs and hard-clamped SwiGLU")
    if y.ndim != 2 or y.dtype != torch.bfloat16 or not 0 < y.shape[0] <= sym_buffer.num_max_tokens_per_rank:
        raise ValueError("y must be BF16 [BS,H] within the buffer capacity")
    bs = y.shape[0]
    _run((sym_buffer.x[:bs], sym_buffer.x_sf[:bs]), sym_buffer.topk_idx[:bs], sym_buffer.topk_weights[:bs],
         l1_weights, l2_weights, sym_buffer, shared_l1_weights=shared_l1_weights, shared_l2_weights=shared_l2_weights,
         out=y, timer=timer, cumulative_stats=cumulative_local_expert_recv_stats,
         activation_clamp=activation_clamp, native_a4=True, rms_weight=rms_weight, rms_eps=rms_eps)


def fp8_fp4_mega_moe(
    y: Tensor,
    l1_weights: WeightPair,
    l2_weights: WeightPair,
    sym_buffer: SymmBuffer,
    shared_l1_weights: WeightPair | None = None,
    shared_l2_weights: WeightPair | None = None,
    cumulative_local_expert_recv_stats: Tensor | None = None,
    recipe: tuple[int, int, int] = (1, 1, 32),
    activation: str = "swiglu",
    activation_clamp: float | None = None,
    fast_math: bool = True,
    *,
    x: Tensor | None = None,
    timer: Tensor | None = None,
    rms_weight: Tensor | None = None,
    rms_eps: float = 1e-6,
) -> None:
    """Write BF16 y in place, return None; accumulate stats if supplied.

    Positional parameters follow DeepGEMM. Ascend-only keyword extensions:
    x is optional BF16 [BS,H] (quantized internally, NOT BF16 GEMM);
    timer is a fresh buffer.allocate_timer() for a separate diagnostic call.
    Routed weights are applied after GMM2; see README numerical compatibility.
    """
    if recipe != (1, 1, 32) or activation not in ("swiglu", "swiglu_soft_clamp") or fast_math is not True:
        raise NotImplementedError("Beta supports recipe=(1,1,32), SwiGLU and default math only")
    if not isinstance(sym_buffer, SymmBuffer):
        raise TypeError("sym_buffer must be this installation's MegaMoE SymmBuffer")
    import torch

    sym_buffer._runtime.ensure_alive()
    if y.ndim != 2 or y.dtype != torch.bfloat16:
        raise ValueError("y must be BF16 [BS,H]")
    bs = y.shape[0]
    if x is not None and (x.dtype != torch.bfloat16 or tuple(x.shape) != (bs, sym_buffer.hidden)):
        raise ValueError("x override must be BF16 [BS,H]; omit x for buffered FP8 input")
    _run(
        (sym_buffer.x[:bs], sym_buffer.x_sf[:bs]) if x is None else x,
        sym_buffer.topk_idx[:bs],
        sym_buffer.topk_weights[:bs],
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights=shared_l1_weights,
        shared_l2_weights=shared_l2_weights,
        out=y,
        timer=timer,
        cumulative_stats=cumulative_local_expert_recv_stats,
        activation_clamp=activation_clamp,
        soft_clamp=activation == "swiglu_soft_clamp",
        rms_weight=rms_weight,
        rms_eps=rms_eps,
    )


def bf16_mega_moe(
    y,
    l1_weights,
    l2_weights,
    sym_buffer,
    shared_l1_weights=None,
    shared_l2_weights=None,
    cumulative_local_expert_recv_stats=None,
    activation="swiglu",
    activation_clamp=None,
    fast_math=True,
) -> None:
    """Write BF16 y in place; inputs and save configuration belong to sym_buffer.

    ``activation`` selects the FFN activation family and overloads the meaning
    of ``activation_clamp``:

    - ``"swiglu"`` (default): ``activation_clamp`` is the dsv4 hard clamp
      limit L (``gate = min(gate, L)``, ``up = clamp(up, -L, L)``) or None.
    - ``"situglu"`` (Kimi K3 SiTU-GLU): ``activation_clamp`` is a
      ``(beta_gate, beta_up)`` tuple of softcap limits
      (``softcap(x, b) = b * tanh(x / b)``); ``beta_up`` of None or 0 keeps
      the up branch linear, and ``None`` defaults to ``(4.0, 25.0)``.
      ``gmm1_save_type='mxfp8'`` is not supported with situglu yet.
    """
    from ._bf16 import run

    run(
        y,
        l1_weights,
        l2_weights,
        sym_buffer,
        shared_l1_weights,
        shared_l2_weights,
        cumulative_local_expert_recv_stats,
        activation,
        activation_clamp,
        fast_math,
    )
