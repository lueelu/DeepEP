"""Host routing regressions; dtype-only doubles never execute device operations."""

from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[2]
DTYPES_ONLY = """
import sys
from types import ModuleType, SimpleNamespace
torch = ModuleType('torch')
torch.int32, torch.int64 = 'int32', 'int64'
sys.modules['torch'] = torch
"""


def run_host(code, *, dtypes=True):
    result = subprocess.run(
        [sys.executable, "-c", (DTYPES_ONLY if dtypes else "") + textwrap.dedent(code)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_multi_buffer_bootstrap_uses_fresh_uid_and_capacity_independent_identity():
    run_host("""
        from deep_ep.backends.direct import buffer
        keys, uids = [], []
        def state(key):
            keys.append(key)
            return len(keys) - 1, []
        def unique():
            uids.append([len(uids) + 1])
            return uids[-1]
        buffer.load_native_module = lambda: SimpleNamespace(
            get_shmem_bootstrap=state, get_shmem_unique_id=unique)
        buffer._bootstrap_all_gather = lambda group, comm, size, value: [value] * size
        group = object()
        first = buffer._prepare_shmem_bootstrap(group, None, 0, 2, 64 << 20, 'udma', False, None, 17)
        second = buffer._prepare_shmem_bootstrap(group, None, 0, 2, 128 << 20, 'udma', False, None, 129)
        assert first[0] != second[0] and first[1] == second[1]
        assert keys[0] == keys[1] and len(uids) == 2
    """)


def test_direct_workspace_hints_retain_combine_and_scale_capacity():
    run_host("""
        from deep_ep import Config, _machine
        from deep_ep.backends.direct import config
        from deep_ep.buffers import elastic as public
        from deep_ep.backends.direct import elastic as direct
        direct._resolve_group_or_comm = lambda world, comm: (0, world, None)
        config.topk_idx_bytes = 8
        public.require_native = lambda name: None
        _machine.select = lambda machine, **kwargs: dict(machine_type=machine)
        # Values are MiB per rank for T=4096 and int64 top-k. The FP8
        # H128 case is limited by dispatch metadata, H1536 by BF16 combine.
        for world, hidden, topk, fp8, mte, udma in [
            (8, 1536, 8, False, 100, 98), (8, 1536, 8, True, 98, 98),
            (64, 1536, 8, False, 794, 778), (64, 1536, 8, True, 778, 778),
            (64, 128, 8, True, 188, 182), (64, 1536, 0, True, 900, 936 if config._MAX_NUM_AIV == 64 else 930),
        ]:
            for machine, expected in [('mesh_pcie', mte), ('global_clos', udma)]:
                size = public.ElasticBuffer.get_buffer_size_hint(world, 4096, hidden, topk, fp8, machine_type=machine)
                assert size == expected << 20, (machine, world, hidden, topk, fp8, size)
                assert size >= world * 4096 * (hidden * 2 + (topk or 128) * 4)
                assert Config(8).get_nvl_buffer_size_hint(hidden * (1 if fp8 else 2), world, 4096,
                    num_topk=topk, use_fp8_dispatch=fp8, machine_type=machine) == size
                assert Config(32).get_scaleup_buffer_size_hint(hidden * 2, world, 4096) >= size
    """)


def test_cached_workspace_covers_channel_padding_and_both_index_widths():
    run_host("""
        from deep_ep.backends.direct import config as c
        world, topk = 128, 16
        for index_bytes in (4, 8):
            c.topk_idx_bytes = index_bytes
            for max_channels in (48, 64):
                c._MAX_NUM_AIV = max_channels
                for tokens in (1, 7, 17, 65, 513, 4096):
                    def hint(compact):
                        return c._direct_buffer_size_hint(world, tokens, 32, 32, topk,
                            reserve_scales=False, compact_dispatch_workspace=compact)
                    udma = hint(True)
                    assert hint(None) == max(udma, hint(False))
                    # Match the native slot address for the last peer/channel.
                    # The final index row and weight row must both fit.
                    highest = 0
                    for channels in range(8, max_channels + 1, 2):
                        channel_tokens = (tokens + channels - 1) // channels
                        stride = (channel_tokens + 7) // 8 * 8
                        rows = world * channels * stride
                        highest = max(highest, channels * stride)
                        packed = rows * topk * (index_bytes + 4)
                        channel_stride = (channels + 7) // 8 * 8
                        notify = 4 * (world**2 + world * channel_stride + world + world * 1024 + channels * world)
                        reserved = world * 512 + (notify + 511) // 512 * 512
                        live = reserved + world * channels * 4 + world * tokens * (4 + topk * (index_bytes + 4))
                        assert live + packed <= udma, (tokens, channels, index_bytes)
                    assert c._max_packed_rows_per_rank(tokens, max_channels) == highest
                    if tokens == 4096 and max_channels == 64:
                        assert highest > tokens  # 64 channels alone would underestimate the hint.
    """)


@pytest.mark.parametrize("peer_state", [-1, 7])
def test_multi_buffer_bootstrap_rejects_incompatible_or_divergent_ids_before_uid(peer_state):
    run_host(f"""
        from deep_ep.backends.direct import buffer
        def forbidden():
            raise AssertionError('must reject before opening a UID listener')
        buffer.load_native_module = lambda: SimpleNamespace(
            get_shmem_bootstrap=lambda key: (1, []), get_shmem_unique_id=forbidden)
        buffer._bootstrap_all_gather = lambda group, comm, size, value: [value, (value[0], {peer_state}, [])]
        try:
            buffer._prepare_shmem_bootstrap(object(), None, 0, 2, 64 << 20, 'udma', False, None)
        except RuntimeError:
            pass
        else:
            raise AssertionError('rank disagreement accepted')
    """)


def test_topology_entries_share_direct_implementation_without_native_loading():
    run_host("""
        import deep_ep
        from deep_ep.backends.direct import api, buffer, elastic
        assert isinstance(object.__new__(api.Buffer), deep_ep.Buffer)
        assert isinstance(object.__new__(api.ElasticBuffer), deep_ep.ElasticBuffer)
        from deep_ep.backends import global_clos, mesh_pcie
        assert global_clos.Buffer is api.Buffer
        assert global_clos.ElasticBuffer is api.ElasticBuffer
        assert issubclass(mesh_pcie.Buffer, api.Buffer)
        assert issubclass(mesh_pcie.ElasticBuffer, api.ElasticBuffer)
        for entry in (global_clos, mesh_pcie):
            assert entry.Buffer.destroy is buffer.Buffer.destroy
            assert entry.ElasticBuffer.destroy is elastic.ElasticBuffer.destroy
            assert isinstance(object.__new__(entry.Buffer), deep_ep.Buffer)
            assert isinstance(object.__new__(entry.ElasticBuffer), deep_ep.ElasticBuffer)
        assert 'deep_ep._C' not in sys.modules
        assert 'deep_ep._clos_C' not in sys.modules
    """)


@pytest.mark.parametrize(
    "first",
    ["deep_ep", "ascend_deepep"]
    + [
        f"ascend_deepep.{name}"
        for name in ("buffer", "elastic", "config", "event", "token_layout", "resources", "dtypes", "utils")
    ],
)
def test_legacy_first_import_is_lazy_and_uses_public_entries(first):
    run_host(
        f"""
        import importlib, sys
        importlib.import_module({first!r})
        import ascend_deepep as old, deep_ep as new
        from ascend_deepep.buffer import Buffer
        from ascend_deepep.elastic import ElasticBuffer, EPHandle
        from ascend_deepep.config import Config
        from ascend_deepep.event import EventHandle, EventOverlap
        assert Buffer is old.Buffer is new.Buffer
        assert ElasticBuffer is old.ElasticBuffer is new.ElasticBuffer
        assert EPHandle is old.EPHandle is new.EPHandle
        assert Config is old.Config is new.Config
        assert EventHandle is old.EventHandle is new.EventHandle
        assert EventOverlap is old.EventOverlap is new.EventOverlap
        assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules
        assert 'deep_ep._C' not in sys.modules and 'deep_ep._clos_C' not in sys.modules
    """,
        dtypes=False,
    )


def test_legacy_extra_exports_reuse_backend_objects():
    run_host("""
        import ascend_deepep as old, deep_ep as new
        from deep_ep.backends import direct as clos
        from ascend_deepep.token_layout import PermuteHandle
        from ascend_deepep.resources import Handle, Slot, SlotState
        from ascend_deepep.dtypes import topk_idx_t
        from ascend_deepep.utils import align_up
        for name in ('PermuteHandle', 'Handle', 'Slot', 'SlotState', 'topk_idx_t'):
            assert getattr(old, name) is getattr(new, name) is getattr(clos, name)
        assert align_up is clos.utils.align_up
        assert align_up(33, 32) == 64
        assert isinstance(object.__new__(clos.EPHandle), old.EPHandle)
    """)


def test_consolidated_submodules_preserve_imports_and_exports():
    run_host("""
        import importlib, importlib.util, sys
        import ascend_deepep as old
        aliases = {
            'buffer': ('deep_ep.buffer', ('Buffer',)),
            'elastic': ('deep_ep.buffers.elastic', ('ElasticBuffer', 'EPHandle')),
            'config': ('deep_ep', ('Config',)),
            'event': ('deep_ep.utils.event', ('EventHandle', 'EventOverlap')),
            'token_layout': ('deep_ep.token_layout', ('PermuteHandle',)),
            'resources': ('deep_ep.backends.direct.resources', ('Handle', 'Slot', 'SlotState')),
            'dtypes': ('deep_ep.backends.direct.dtypes', ('topk_idx_t',)),
            'utils': ('deep_ep.backends.direct.utils', ('align_up',)),
        }
        for name, (target, exports) in aliases.items():
            fullname = 'ascend_deepep.' + name
            module = importlib.import_module(fullname)
            assert getattr(old, name) is module is sys.modules[fullname]
            assert module.__name__ == fullname
            assert importlib.util.find_spec(fullname).name == fullname
            assert module.__all__ == list(exports)
            assert set(exports) <= set(dir(module))
            scope = {}
            exec('from ' + fullname + ' import *', scope)
            for symbol in exports:
                assert scope[symbol] is getattr(importlib.import_module(target), symbol)
            try:
                module.not_a_legacy_export
            except AttributeError:
                pass
            else:
                raise AssertionError('unknown compatibility export accepted')
        saved = old.buffer
        importlib.reload(old)
        assert old.buffer is saved
        scope = {'__package__': 'ascend_deepep'}
        exec('from .buffer import Buffer', scope)
        assert scope['Buffer'] is old.Buffer
        assert 'deep_ep._C' not in sys.modules and 'deep_ep._clos_C' not in sys.modules
    """)


@pytest.mark.parametrize("ep", [2, 4, 8, 16, 32, 64, 128])
def test_public_config_and_helpers_work_with_auto_policy(ep):
    run_host(f"""
        import ascend_deepep as old, deep_ep as new
        from deep_ep.backends.direct.config import Config as InternalConfig
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        policy = resolve_udma_policy(True, {ep}, 'udma', None, None, None, None, None)
        for config in (None, new.Config(), old.Config(), InternalConfig(),
                       new.Buffer.get_dispatch_config({ep}), new.Buffer.get_combine_config({ep})):
            resolved = policy.resolve_config(config, 32)
            assert (resolved.num_aiv or 32) == 32
            assert resolved.udma_peers_per_worker == policy.peers_per_worker
        assert new.Config().num_aiv == 32
        assert not new.Config()._udma_peers_explicit
        assert not new.Config()._udma_wqes_explicit
        for keyword in ('num_aiv', 'num_sms', 'num_compute_units'):
            resolved = policy.resolve_config(new.Config(**{{keyword: 64}}), 32)
            assert resolved.num_aiv == 64
        config = new.Config(32, 8, 512, 16, 1024, udma_peers_per_worker=2, udma_wqes_per_visit=16)
        resolved = policy.resolve_config(config, 32)
        assert (resolved.num_max_nvl_chunked_send_tokens, resolved.num_max_nvl_chunked_recv_tokens,
                resolved.num_max_rdma_chunked_send_tokens, resolved.num_max_rdma_chunked_recv_tokens) == (8, 512, 16, 1024)
        assert config.udma_peers_per_worker == 2 and config.udma_wqes_per_visit == 16
        assert config.get_nvl_buffer_size_hint(12288, {ep}, 129) == config._impl.get_nvl_buffer_size_hint(12288, {ep}, 129)
        for bad in (object(), SimpleNamespace(_impl=config._impl)):
            try:
                policy.resolve_config(bad, 32)
            except TypeError:
                pass
            else:
                raise AssertionError('unrelated configuration accepted')
    """)


@pytest.mark.parametrize("operation", ["dispatch", "combine"])
def test_v1_public_config_reaches_native_argument_conversion(operation):
    run_host(f"""
        import deep_ep
        from deep_ep.backends.direct import buffer as m
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        from deep_ep.backends.direct.api import Buffer
        class Converted(Exception): pass
        def convert(config):
            assert config.num_aiv == 32
            assert config.udma_peers_per_worker == 1
            raise Converted
        m._config_to_native_args = convert
        m._get_allocation_stream_id = lambda _: 0
        m._is_capturing = lambda: False
        obj = SimpleNamespace(_ensure_alive=lambda: None, num_max_tokens_per_rank=None,
            _udma_auto_policy=resolve_udma_policy(True, 8, 'udma', None, None, None, None, None), rank=0)
        kwargs = {{'config': deep_ep.Config()}}
        if {operation!r} == 'combine': kwargs['handle'] = ()
        try:
            getattr(Buffer, {operation!r})(obj, object(), **kwargs)
        except Converted:
            pass
        else:
            raise AssertionError('public Config did not reach native argument conversion')
    """)


@pytest.mark.parametrize("operation", ["fresh", "cached", "combine"])
@pytest.mark.parametrize("requested", [None, 0, 8, 32, 64])
def test_v2_core_defaults_and_handle_inheritance(operation, requested):
    run_host(f"""
        from deep_ep.backends.direct import elastic as m
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        from deep_ep.backends.direct.api import ElasticBuffer
        from contextlib import contextmanager
        class ReadyForDevice(Exception): pass
        counts = []
        policy = resolve_udma_policy(True, 8, 'udma', None, None, None, None, None)
        def resolve(count, *args, **kwargs):
            counts.append(count)
            return policy.for_num_aiv(count)
        @contextmanager
        def stop_before_device(*args):
            raise ReadyForDevice
            yield
        for name in ('_validate_dispatch_scope', '_validate_dispatch_tensors', '_validate_combine_tensors'):
            setattr(m, name, lambda *a: None)
        m.load_native_module = lambda: SimpleNamespace(dispatch_notify_cores_version=1)
        m._get_allocation_stream_id = lambda _: 0
        m._try_record_event = lambda _: None
        m._use_stream_after_event = stop_before_device
        x = SimpleNamespace(size=lambda dim: (129, 6144)[dim], element_size=lambda: 2, dtype="torch.bfloat16")
        topk = SimpleNamespace(size=lambda dim: (129, 8)[dim])
        handle = SimpleNamespace(num_sms=64, num_experts=256, num_max_tokens_per_rank=129,
            expert_alignment=1, do_expand=False, topk_idx=topk,
            _dispatch_layout=(None,) * 6)
        def no_estimate(*args): raise AssertionError('default still uses theoretical estimator')
        obj = SimpleNamespace(_ensure_alive=lambda: None, _validate_handle=lambda _: None,
            use_fp8_dispatch=False, fused_layout_notify=False, num_max_tokens_per_rank=129, num_ranks=8, hidden=6144, num_topk=8,
            get_buffer_size_hint=lambda *a: 0, group=None, allow_hybrid_mode=True,
            num_bytes=1, num_device_aiv=64, get_theoretical_num_sms=no_estimate,
            _udma_auto_policy=SimpleNamespace(for_launch=resolve), transport='udma', _udma_schedule="peer",
            _communication_stream=None, _unpack_bias=lambda _: (None, None),
            _udma_config=SimpleNamespace(udma_peers_per_worker=1, udma_wqes_per_visit=8))
        requested = {requested!r}
        mismatch = {operation!r} == 'combine' and requested in (8, 32)
        kwargs = {{}} if requested is None else {{'num_sms': requested}}
        try:
            if {operation!r} == 'combine':
                ElasticBuffer.combine(obj, x, handle, **kwargs)
            elif {operation!r} == 'cached':
                ElasticBuffer.dispatch(obj, x, handle=handle, **kwargs)
            else:
                ElasticBuffer.dispatch(obj, x, topk_idx=topk, num_experts=256, **kwargs)
        except ReadyForDevice:
            assert not mismatch
            assert counts == [(requested or 32) if {operation!r} == 'fresh' else (requested or 64)]
        except ValueError as exc:
            assert mismatch and 'must match' in str(exc), str(exc)
        else:
            raise AssertionError('did not stop at native submission boundary')
    """)


@pytest.mark.parametrize("channels", [32, 64])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("expanded", [False, True])
def test_cached_core_override_preserves_handle_and_native_channel_layout(channels, weighted, expanded):
    run_host(f"""
        from contextlib import nullcontext
        from deep_ep.backends.direct import elastic as m
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        from deep_ep.backends.direct.api import ElasticBuffer
        class Submitted(Exception): pass
        for name in ('_validate_dispatch_scope', '_validate_dispatch_tensors'):
            setattr(m, name, lambda *a: None)
        m.load_native_module = lambda: SimpleNamespace(
            dispatch_notify_cores_version=1, dispatch_metadata_output_version=2)
        m._get_allocation_stream_id = lambda _: 0
        m._try_record_event = lambda _: None
        m._use_stream_after_event = lambda *a: nullcontext()
        m.torch = torch
        torch.empty = lambda *a, **k: object()
        x = SimpleNamespace(size=lambda dim: (129, 2816)[dim], element_size=lambda: 2,
                            dtype='torch.bfloat16', device='npu:0')
        topk = SimpleNamespace(size=lambda dim: (129, 8)[dim])
        weights = object() if {weighted} else None
        layout = tuple(object() for _ in range(6))
        plan = object()
        handle = SimpleNamespace(num_sms=32, num_channels={channels}, num_experts=256,
            num_max_tokens_per_rank=129, expert_alignment=1, do_expand={expanded},
            topk_idx=topk, num_recv_tokens=200, _dispatch_layout=layout, _dispatch_plan=plan)
        snapshot = dict(vars(handle))
        policy = resolve_udma_policy(True, 8, 'udma', None, None, None, None, None)
        counts = []
        def resolve(count, *a, **k):
            counts.append(count)
            return policy.for_num_aiv(count)
        submitted = []
        def native(*args):
            submitted.append(args)
            assert args[8] is layout[0] and args[9] is layout[1]
            assert args[5] is layout[4] and args[20] is plan
            assert args[3] is weights
            assert args[12] == counts[-1]
            split = counts[-1] != {channels}
            assert len(args) == (25 if split else 24 if {weighted} else 22)
            if split: assert args[-1] == {channels}
            if {weighted}: assert args[22] is layout[5] and args[23] == (not {expanded})
            elif split: assert args[22:24] == (None, False)
            raise Submitted
        obj = SimpleNamespace(_ensure_alive=lambda: None, _validate_handle=lambda _: None,
            use_fp8_dispatch=False, fused_layout_notify=False, num_max_tokens_per_rank=129,
            num_ranks=8, hidden=2816, num_topk=8, num_bytes=1, num_device_aiv=64,
            get_buffer_size_hint=lambda *a: 0, group=None, allow_hybrid_mode=True,
            _udma_auto_policy=SimpleNamespace(for_launch=resolve), transport='udma',
            _udma_schedule='peer', _communication_stream=None, _unpermute_pipeline_chunk_tokens=0,
            _use_early_single_source_combine=False,
            _native=SimpleNamespace(intranode_dispatch_with_plan=native))
        # Reuse one handle after changing the launch size, then restore its default.
        for requested in (8, 64, 32, 0):
            try:
                ElasticBuffer.dispatch(obj, x, handle=handle, num_sms=requested,
                                      topk_weights=weights, do_expand={expanded})
            except Submitted:
                pass
            else:
                raise AssertionError('native dispatch was not reached')
            assert counts[-1] == (requested or 32)
            assert vars(handle) == snapshot
        assert len(submitted) == 4
        if {expanded}:
            handle._permute_layout = (object(), object(), object(), [200])
            handle.num_expanded_tokens = 200
            obj._native.intranode_dispatch_with_plan = lambda *a: (
                x, None, None, weights, [], *layout[:4], layout[5], plan)
            expansion = []
            def permute(*args):
                expansion.append(args)
                assert args[9] is None or args[9] is handle._permute_layout[2]
                raise Submitted
            obj._native.permute = permute
            for device in (48, 64):
                if device < {channels}: continue
                obj.num_device_aiv = device
                for cores in (0, 2, 8, 32):
                    try:
                        ElasticBuffer.dispatch(obj, x, handle=handle, num_sms=8,
                                              topk_weights=weights, do_expand=True, permute_num_sms=cores)
                    except Submitted: pass
                    else: raise AssertionError('permute not reached')
                    assert expansion[-1][10] == (cores or device)
                    assert handle.num_sms == 32 and handle.num_channels == {channels}
            obj.num_device_aiv = 64
            for cores in (-2, 3, 66, True, 8.0):
                before = len(expansion)
                try:
                    ElasticBuffer.dispatch(obj, x, handle=handle, num_sms=8,
                                          do_expand=True, permute_num_sms=cores)
                except (TypeError, ValueError): pass
                else: raise AssertionError('invalid permute core count accepted')
                assert len(expansion) == before
            obj._use_single_source_combine = False
            obj._native.get_dispatch_layout = lambda *a: (None,) * 4
            obj._native.get_dispatch_layout_v2_simt = obj._native.get_dispatch_layout
            m.load_native_module = lambda: SimpleNamespace(dispatch_notify_cores_version=1, v2_simt_layout_version=1)
            obj._native.intranode_dispatch_with_handle = lambda *a: (
                (x, None, topk, weights, [200], *layout[:4], layout[5], plan), (None,) * 4)
            for cores in (0, 8, 32):
                try:
                    ElasticBuffer.dispatch(obj, x, topk_idx=topk, num_experts=256,
                                          num_sms=8, do_expand=True, permute_num_sms=cores)
                except Submitted: pass
                else: raise AssertionError('fresh permute not reached')
                assert expansion[-1][10] == (cores or 64)
                assert expansion[-1][9] is None
        for transport, schedule in [('mte', 'peer'), ('udma', 'token')]:
            obj.transport, obj._udma_schedule = transport, schedule
            try:
                ElasticBuffer.dispatch(obj, x, handle=handle, num_sms=8, do_expand={expanded})
            except ValueError as exc:
                assert 'independent cached dispatch cores require UDMA peer' in str(exc)
            else:
                raise AssertionError('unsupported override accepted')
        obj.transport, obj._udma_schedule = 'udma', 'peer'
        obj._unpermute_pipeline_chunk_tokens = 64
        if {expanded}:
            try:
                ElasticBuffer.dispatch(obj, x, handle=handle, num_sms=8, do_expand=True)
            except ValueError as exc:
                assert 'contiguous serial aggregation' in str(exc)
            else:
                raise AssertionError('pipeline layout mismatch accepted')
    """)


def test_local_operators_accept_explicit_tensors_without_buffer_or_distributed_state():
    run_host("""
        import deep_ep
        from deep_ep import token_layout
        # These doubles expose only the local entrypoints: no runtime object,
        # communication stream, rank, process group or device readback exists.
        x = SimpleNamespace(size=lambda dim: (3,65)[dim])
        topk = SimpleNamespace(size=lambda dim: (3,2)[dim])
        output, scales, weights, offsets, counts, mapping = (object() for _ in range(6))
        calls = []
        def permute(*args):
            calls.append(('permute',args))
            return output, scales if args[1] is not None else None, weights, offsets, counts, mapping
        def unpermute(*args):
            calls.append(('unpermute',args))
            return output, weights
        token_layout.load_native_module = lambda: SimpleNamespace(local_permute=permute,local_unpermute=unpermute)
        out,w,h = deep_ep.permute(x,topk,[2,2])
        assert (out,w) == (output,weights)
        assert calls[-1][1][-1] == 0
        assert (h.num_recv_tokens,h.num_expanded_tokens,h.num_topk) == (3,4,2)
        assert h.recv_to_expanded_idx is mapping
        out,w,same = deep_ep.permute((x,scales),handle=h,num_sms=8)
        assert same is h and out == (output,scales)
        assert calls[-1][1][2:10] == (None,None,[],1,4,offsets,counts,mapping)
        expanded = SimpleNamespace(size=lambda dim: (4,65)[dim])
        assert deep_ep.unpermute(expanded,handle=h,expanded_values=weights) == (output,weights)
        assert calls[-1][1] == (expanded,None,weights,mapping,0)
        deep_ep.unpermute(expanded,mapping,topk_weights=weights,num_sms=32)
        assert calls[-1][1] == (expanded,weights,None,mapping,32)
        for bad in (-2,3,True,8.0):
            before = len(calls)
            for op in (lambda: deep_ep.permute(x,topk,[2,2],num_sms=bad),
                       lambda: deep_ep.unpermute(expanded,mapping,num_sms=bad)):
                try: op()
                except (ValueError,TypeError): pass
                else: raise AssertionError('invalid local core count accepted')
            assert len(calls) == before
        for op in (lambda: deep_ep.permute(x),
                   lambda: deep_ep.permute(x,topk,[2,-1]),
                   lambda: deep_ep.permute(x,topk,[2,3],expert_alignment=2),
                   lambda: deep_ep.permute(x,topk,[2,2],handle=h),
                   lambda: deep_ep.permute(expanded,handle=h),
                   lambda: deep_ep.unpermute(x,handle=h),
                   lambda: deep_ep.unpermute(expanded,mapping,handle=h),
                   lambda: deep_ep.unpermute(expanded)):
            before = len(calls)
            try: op()
            except (ValueError,TypeError): pass
            else: raise AssertionError('invalid layout accepted')
            assert len(calls) == before
    """)


def test_buffer_token_layout_use_native_device_default_or_explicit_config():
    run_host("""
        from contextlib import nullcontext
        from deep_ep.backends.direct import buffer as m
        from deep_ep.token_layout import PermuteHandle
        class Submitted(Exception): pass
        m._get_allocation_stream_id = lambda *a: None
        m._use_comm_stream_after_dependency = lambda *a: nullcontext()
        calls = []
        def native(*args):
            calls.append(args)
            raise Submitted
        b = SimpleNamespace(_ensure_alive=lambda: None, _communication_stream=None,
                            _native=SimpleNamespace(permute=native, unpermute=native))
        x = SimpleNamespace(size=lambda dim: 4)
        h = PermuteHandle(object(), object(), object(), [4], 4, 4, 2, 1)
        for config, cores in ((None,0), (m.Config(8),8), (m.Config(32),32)):
            for op in ('fresh', 'cached', 'unpermute'):
                try:
                    if op == 'unpermute':
                        m.Buffer.unpermute(b, x, h, config=config)
                    elif op == 'cached':
                        m.Buffer.permute(b, x, handle=h, config=config)
                    else:
                        m.Buffer.permute(b, x, recv_topk_idx=object(), num_tokens_per_expert=[4], config=config)
                except Submitted: pass
                else: raise AssertionError('native operation not reached')
                assert calls[-1][4 if op == 'unpermute' else 10] == cores
    """)


@pytest.mark.parametrize(
    "ep,cores,peers,workers",
    [
        (8, 8, 2, 2),
        (16, 8, 2, 1),
        (32, 8, 4, 1),
        (64, 8, 8, 1),
        (128, 20, 8, 1),
    ],
)
def test_low_core_policy_preserves_core_count_and_runtime_qp_lanes(ep, cores, peers, workers):
    run_host(f"""
        import deep_ep
        from dataclasses import FrozenInstanceError
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        base = resolve_udma_policy(True, {ep}, 'udma', None, None, None, None, None)
        before = base.signature()
        selected = base.for_num_aiv({cores})
        assert (selected.peers_per_worker, selected.workers_per_peer) == ({peers}, {workers})
        assert selected.workers_per_peer == base.workers_per_peer
        assert selected.qps_per_worker == base.qps_per_worker == 1
        assert selected.wqes_per_visit == base.wqes_per_visit
        assert selected.send_workers <= {cores}
        for config in (deep_ep.Config({cores}), base.config({cores})):
            effective = base.resolve_config(config, 32)
            assert effective.num_aiv == {cores}
            assert effective.udma_peers_per_worker == {peers}
        assert base.signature() == before  # A later handle cannot change earlier handles' schedule.
        assert base.for_num_aiv({cores}) == selected
        assert base.for_num_aiv(32) == base
        assert base.for_num_aiv(64) == base
        try: selected.peers_per_worker = 1
        except FrozenInstanceError: pass
        else: raise AssertionError('policy is mutable')
    """)


def test_auto_policy_budget_boundaries_and_manual_opt_out():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        for ep in range(2, 257):
            base = resolve_udma_policy(True, ep, 'udma', None, None, None, None, None)
            for cores in range(2, 65, 2):
                feasible = cores >= 8 and ((ep - 1 + 31) // 32) * base.workers_per_peer <= min(cores, 32)
                try: chosen = base.for_num_aiv(cores)
                except ValueError:
                    assert not feasible, (ep, cores)
                else:
                    assert (chosen.peer_order == 0 and chosen.peers_per_worker <= 32) and chosen.send_workers <= min(cores, 32), (ep, cores)
                    assert chosen.peers_per_worker in (1, 2, 4, 8, 16, 32)
                    assert chosen.config(cores).num_aiv == cores
        base = resolve_udma_policy(True, 32, 'udma', None, None, None, None, None)
        assert base.for_num_aiv(0) == base
        for bad in (False, True, 8.0, -2, 1, 3, 66):
            try: base.for_num_aiv(bad)
            except (TypeError, ValueError): pass
            else: raise AssertionError(('invalid/unrepresentable budget accepted', bad))
        assert base.for_num_aiv(0) == base
        assert resolve_udma_policy(False, 16, 'udma', 'peer', 'rank', 'rank', None, None,
                                   workers=1, qps=1, peers=1, wqes=8) is None
    """)


def test_bandwidth_reports_the_operation_policy_not_the_buffer_default():
    run_host("""
        sys.path.insert(0, 'benchmarks/clos')
        from bench_v2_bandwidth import effective_udma_config
        from deep_ep.backends.direct.config import Config
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        base = resolve_udma_policy(True, 8, 'udma', None, None, None, None, None)
        buffer = SimpleNamespace(udma_auto_policy=base, udma_schedule='peer',
            udma_dispatch_peer_order='rank', udma_combine_peer_order='rank',
            udma_ranks_per_group=None, udma_peers_per_group_per_worker=None,
            udma_workers_per_peer=2, udma_qps_per_worker=1)
        for config in (effective_udma_config(buffer, num_aiv=8), effective_udma_config(buffer, Config(8))):
            assert config['udma_peers_per_worker'] == 2
            assert config['udma_workers_per_peer'] == 2
            assert config['udma_wqes_per_visit'] == 8
        assert effective_udma_config(buffer, num_aiv=32)['udma_peers_per_worker'] == 1
        assert base.peers_per_worker == 1
    """)


def test_udma_combine_core_overrides_reach_native_and_preserve_handle():
    run_host("""
        from contextlib import nullcontext
        from deep_ep.backends.direct import elastic as m
        calls, policies = [], []
        epilogue = SimpleNamespace(run=lambda: ("out", None))
        def begin(*args):
            calls.append(args)
            return epilogue
        b = object.__new__(m.ElasticBuffer)
        b._destroyed = False
        b._native = SimpleNamespace(_intranode_combine_begin=begin)
        def forbidden_lock(*args, **kwargs):
            raise AssertionError('combine acquired a lifecycle lock')
        b._lifecycle_lock = SimpleNamespace(acquire=forbidden_lock)
        b.num_device_aiv = 64
        b.transport = "udma"
        b._udma_auto_policy = SimpleNamespace(for_launch=lambda n, *a, **kw: (
            policies.append(n) or SimpleNamespace(peers_per_worker=4, wqes_per_visit=8, native_plan=lambda: [])))
        b._unpermute_pipeline_chunk_tokens = 0
        b._use_early_single_source_combine = False
        b._communication_stream = None
        b._validate_handle = lambda h: None
        b._unpack_bias = lambda bias: (None, None)
        b._finish_comm_event = lambda *a: "event"
        m._validate_combine_tensors = lambda *a: None
        m._get_allocation_stream_id = lambda *a: None
        m._try_record_event = lambda *a: None
        m._use_stream_after_event = lambda *a: nullcontext()
        m._record_recv_outputs_on_current_stream = lambda *a: None
        layout = tuple(object() for _ in range(6))
        h = SimpleNamespace(num_sms=48, do_expand=False, _dispatch_layout=layout,
                            num_max_tokens_per_rank=128)
        for opts, expected in [({}, (48,48)),
                ({'combine_num_sms':8}, (8,48)),
                ({'reduce_num_sms':8}, (48,8)),
                ({'num_sms':48,'combine_num_sms':20,'reduce_num_sms':8}, (20,8)),
                ({'combine_num_sms':64,'reduce_num_sms':16}, (64,16))]:
            assert b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, **opts) == ("out", None, "event")
            assert (calls[-1][8], calls[-1][-3]) == expected
            assert calls[-1][-1] is layout[1]
            assert policies[-1] == expected[0]
            assert calls[-1][6] is layout[2]
            assert h.num_sms == 48 and h._dispatch_layout is layout
        for field in ('combine_num_sms', 'reduce_num_sms'):
            for value in (-2, 3, 66, True, 8.0):
                before = len(calls)
                try:
                    b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, **{field:value})
                except (ValueError, TypeError):
                    pass
                else:
                    raise AssertionError((field,value))
                assert len(calls) == before
        # Ordinary aggregation defaults to all device AIVs, independently of
        # communication/reduce, and allows explicit local-operation overrides.
        aggregates = []
        b._native.unpermute = lambda *args: (aggregates.append(args) or (args[0], None))
        b._use_single_source_combine = False
        h.do_expand = True
        h._permute_layout = (None, None, object(), None)
        b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, combine_num_sms=8, reduce_num_sms=16)
        assert aggregates[-1][4] == 64
        assert (calls[-1][8], calls[-1][-3]) == (8,16)
        for cores in (2, 8, 32, 48, 64):
            b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h,
                      combine_num_sms=8, reduce_num_sms=16, unpermute_num_sms=cores)
            assert aggregates[-1][4] == cores
            assert (calls[-1][8], calls[-1][-3]) == (8,16)
            assert h.num_sms == 48
        b.num_device_aiv = 48
        b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h)
        assert aggregates[-1][4] == 48
        b.num_device_aiv = 64
        for cores in (-2, 3, 66, True, 8.0):
            before = len(aggregates)
            try:
                b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h,
                          unpermute_num_sms=cores)
            except (ValueError, TypeError): pass
            else: raise AssertionError('invalid unpermute cores accepted')
            assert len(aggregates) == before
        for early, chunk in ((True,0), (False,32)):
            b._use_early_single_source_combine = early
            b._unpermute_pipeline_chunk_tokens = chunk
            try:
                b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h,
                          unpermute_num_sms=32)
            except ValueError as e: assert 'serial aggregation' in str(e)
            else: raise AssertionError('coupled unpermute override accepted')
        b._use_early_single_source_combine = False
        before = len(calls)
        b._unpermute_pipeline_chunk_tokens = 32
        try:
            b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, combine_num_sms=8)
        except ValueError as e:
            assert 'contiguous serial aggregation' in str(e)
        else:
            raise AssertionError('pipeline accepted changed channel count')
        assert len(calls) == before
        h.do_expand = False
        b._unpermute_pipeline_chunk_tokens = 0
        b.num_device_aiv = 56
        for field in ('combine_num_sms', 'reduce_num_sms'):
            try:
                b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, **{field:64})
            except ValueError:
                pass
            else:
                raise AssertionError('device core limit ignored')
        b.transport = "mte"
        for opts in ({'combine_num_sms':8}, {'reduce_num_sms':8}):
            try:
                b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, **opts)
            except ValueError as e:
                assert 'UDMA' in str(e)
            else:
                raise AssertionError('MTE accepted independent cores')
        b._destroyed = True
    """)


def test_serial_expanded_combine_uses_unexpanded_plan_after_aggregate():
    run_host("""
        from contextlib import nullcontext
        from deep_ep.backends.direct import elastic as m
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        m._validate_combine_tensors = lambda *a: None
        m._get_allocation_stream_id = lambda *a: None
        m._try_record_event = lambda *a: None
        m._use_stream_after_event = lambda *a: nullcontext()
        m._record_recv_outputs_on_current_stream = lambda *a: None
        b = object.__new__(m.ElasticBuffer)
        b._destroyed = False
        b.num_device_aiv = 64
        b.transport = 'udma'
        b._udma_schedule = 'peer'
        b._udma_qps_per_worker = 1
        b._communication_stream = None
        b._validate_handle = lambda h: None
        b._unpack_bias = lambda bias: (None,None)
        b._finish_comm_event = lambda *a: None
        x = SimpleNamespace(size=lambda dim: (128,2816)[dim],element_size=lambda:2,dtype='torch.bfloat16')
        h = SimpleNamespace(num_sms=32,do_expand=True,num_max_tokens_per_rank=128,
            _dispatch_layout=tuple(object() for _ in range(6)),
            _permute_layout=(None,None,object(),None),_single_source_slots=object())
        base = resolve_udma_policy(True,4,'udma',None,None,None,None,None)
        b._udma_auto_policy = base
        for early, chunk in ((False,0),(True,0),(False,32)):
            b._use_early_single_source_combine = early
            b._unpermute_pipeline_chunk_tokens = chunk
            for single in (False,True):
                if chunk and not single: continue
                b._use_single_source_combine = single
                for weights in (None,object()):
                    events, calls = [], []
                    def unpermute(*args):
                        events.append('unpermute')
                        assert args[2] is weights
                        assert args[3] is h._permute_layout[2]
                        assert args[6:] == (None, None)
                        return x,weights
                    def begin(*args):
                        events.append('begin')
                        calls.append(args)
                        return SimpleNamespace(run=lambda: (x,weights))
                    b._native = SimpleNamespace(unpermute=unpermute,_intranode_combine_begin=begin)
                    if early or chunk:
                        try:
                            b.combine(x,h,topk_weights=weights)
                        except ValueError as exc:
                            assert 'contiguous serial aggregation' in str(exc)
                        else:
                            raise AssertionError('mixed expanded source addresses accepted')
                        assert events == []
                        continue
                    b.combine(x,h,topk_weights=weights)
                    expected = base.for_launch(32,5632,'weighted' if weights is not None else 'combine',
                                               bf16=True,expanded=False)
                    assert calls[-1][-2] == expected.native_plan()
                    assert calls[-1][-1] is h._dispatch_layout[1]
                    assert events == ['unpermute','begin']
                    assert calls[-1][15:19] == (None, None, None, 0)
        b._destroyed = True
    """)


def test_launch_profiles_are_immutable_cached_and_ep_scoped():
    run_host("""
        from dataclasses import FrozenInstanceError
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy, _PROFILES
        for (ep, cores, op), (p, w, q, visit, copy, _) in _PROFILES.items():
            base = resolve_udma_policy(True, ep, 'udma', None, None, None, None, None)
            before = base.signature()
            args = (cores, 5632, op)
            plan = base.for_launch(*args, bf16=True)
            assert plan is base.for_launch(*args, bf16=True)
            assert plan.native_plan()[:7] == [1, 0, min(ep,16), p, w, q, visit]
            assert plan.self_copy == (copy or 2)
            assert plan.send_workers <= cores and plan.send_workers * q <= 32
            assert base.signature() == before
            try: plan.peers_per_worker = 8
            except FrozenInstanceError: pass
            else: raise AssertionError('mutable launch policy')
            for kwargs in ({'v2': False}, {'bf16': False}):
                fallback = base.for_launch(*args, **{'bf16': True, **kwargs})
                assert fallback.peer_order == 0 and fallback.self_copy == 2 and fallback.weight_mode == 0
    """)


def test_weighted_combine_uses_row_bytes_and_spare_aivs():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy

        for ep, cores in ((4,8), (8,20), (16,20), (32,32), (64,48), (128,64)):
            policy = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            for row_bytes, mode in ((5632,2), (7168,2), (7170,1), (8192,1), (12288,1)):
                plan = policy.for_launch(cores,row_bytes,'weighted',bf16=True)
                assert plan.send_workers < cores, (ep, cores, plan)
                expected = 0 if ep == 128 else 2 if ep == 64 or (ep in (16,32) and row_bytes <= 8192) else mode
                if ep in (4,8,16):
                    expected = 1
                assert plan.weight_mode == expected, (ep, cores, row_bytes, plan)
        policy = resolve_udma_policy(True,8,'udma',None,None,None,None,None)
        plan = policy.for_launch(8,7168,'weighted',bf16=True)
        assert plan.send_workers == 7 and plan.weight_mode == 1

        policy = resolve_udma_policy(True,64,'udma',None,None,None,None,None)
        for cores in (32,48):
            for row_bytes in (8192, 9216, 12288):
                plan = policy.for_launch(cores,row_bytes,'weighted',bf16=True)
                assert plan.weight_mode == 2
    """)


def test_ep16_weight_row_limit_preserves_payload_plan_across_core_budgets():
    run_host("""
        from dataclasses import replace
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy

        policy = resolve_udma_policy(True,16,'udma',None,None,None,None,None)
        for cores in range(8,65,2):
            reference = policy.for_launch(cores,12288,'weighted',bf16=True)
            assert reference.weight_mode == 1
            for size in (5632,7168,7170,8190,8192,8194,12288):
                plan = policy.for_launch(cores,size,'weighted',bf16=True)
                tier = 8 if cores < 32 else 32
                expected = 2 if size <= 8192 and plan.send_workers < tier else 1
                assert plan.weight_mode == expected, (cores,size,plan)
                assert replace(plan,weight_mode=1) == reference
        assert policy.for_launch(48,8192,'weighted',bf16=True).native_plan() == [1,0,16,2,1,1,8,2,2]
        assert policy.for_launch(48,12288,'weighted',bf16=True).native_plan() == [1,0,16,2,1,1,8,2,1]
    """)


def test_fitted_weight_payload_plans_and_reports_follow_row_preference():
    run_host("""
        from dataclasses import asdict
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        sys.path.insert(0, 'benchmarks/clos')
        from bench_v2_bandwidth import effective_udma_config

        for ep, visit, mode in ((32,32,1), (64,8,2)):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            before = base.signature()
            for cores in (0,32,34,48,62,64):
                for row_bytes in (8192,8193,8194,9216,10240,12286,12287,12288):
                    plan = base.for_launch(cores,row_bytes,'weighted',bf16=True)
                    expected_mode = 2 if row_bytes <= 8192 else mode
                    assert plan.native_plan() == [1,0,16,4,1,1,visit,2,expected_mode]
                    assert plan.send_workers == ep // 4
                    assert plan.send_workers < 32 and (plan.peer_order == 0 and plan.peers_per_worker <= 32)
                    assert plan is base.for_launch(cores,row_bytes,'weighted',bf16=True)
                    buffer = SimpleNamespace(udma_auto_policy=base, udma_schedule='peer',
                        udma_dispatch_peer_order='rank',udma_combine_peer_order='rank',
                        udma_ranks_per_group=16,udma_peers_per_group_per_worker=None,
                        udma_workers_per_peer=1,udma_qps_per_worker=1)
                    report = effective_udma_config(buffer,num_aiv=cores,row_bytes=row_bytes,bf16=True)
                    assert report['operation_plans']['weighted'] == asdict(plan)
            # Unweighted and dispatch retain their existing plans at both widths.
            for op in ('dispatch','combine'):
                assert base.for_launch(32,8192,op,bf16=True) == base.for_launch(32,5632,op,bf16=True)
                assert base.for_launch(32,12288,op,bf16=True) == base.for_launch(32,5632,op,bf16=True)
            for size in (3072,5632,7168,7170,8190,8191,12289,12290,14336):
                p = base.for_launch(32,size,'weighted',bf16=True)
                assert p.wqes_per_visit == 32
            for cores in ((8,20,64) if ep == 32 else (8,20)):
                p = base.for_launch(cores,8192,'weighted',bf16=True)
                assert p.peer_order == 0
                weight_cores = (8 if cores < 32 else 32) if ep == 64 else cores
                assert p.weight_mode == (2 if p.send_workers < weight_cores else 1)
            assert base.for_launch(32,8192,'weighted',bf16=True,expanded=True) == base.for_launch(
                32,8192,'weighted',bf16=True)
            for opts in ({'v2':False}, {'bf16':False}):
                p = base.for_launch(32,8192,'weighted',**{'bf16':True,**opts})
                assert p.native_plan()[1:] == [0,16,4,1,1,32,2,0]
            assert base.signature() == before
    """)


def test_weight_preference_does_not_return_to_simt_as_rows_grow():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy, _simt_weight_row_fits

        for ep, limit in ((4,7168),(16,8192),(32,8192),(48,7168),(64,12288),(96,12288)):
            assert _simt_weight_row_fits(ep,limit)
            assert not _simt_weight_row_fits(ep,limit+1)
        for ep in (128,192,256):
            assert _simt_weight_row_fits(ep,1<<20)
        sizes = sorted(set(range(256,32769,256)) | {2047,2049,4095,4097,7167,7169,8191,8193,12287,12289})
        for ep in (4,8,16,32,48,64,96,128,192,256):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            for cores in range(8,65,2):
                try: base.for_num_aiv(cores)
                except ValueError: continue
                udma_seen = False
                for size in sizes:
                    plan = base.for_launch(cores,size,'weighted',bf16=True)
                    preferred = _simt_weight_row_fits(ep,size)
                    weight_cores = (8 if cores < 32 else 32) if ep in (8,16,64) else min(cores,32)
                    simt = plan.weight_mode != 1 and plan.send_workers < weight_cores
                    # EP4/8 reserve the low-core sender budget for UDMA weights.
                    rank_keeps_udma = weight_cores == 8 and ep in (4,8) and size <= 12288
                    assert simt == (preferred and plan.send_workers < weight_cores and not rank_keeps_udma)
                    assert not (udma_seen and preferred), (ep,size)
                    udma_seen |= not preferred
    """)


def test_core_tiers_preserve_actual_budgets_and_capacity():
    run_host("""
        from dataclasses import replace
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy, _PROFILES

        for (ep, tier, op), (p, w, q, visit, _, auxiliary_budget) in _PROFILES.items():
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            for cores in (range(8,16,2) if tier == 8 else range(32,65,2)):
                plan = base.for_launch(cores,5632,op,bf16=True)
                assert plan.native_plan()[:7] == [1,0,min(ep,16),p,w,q,visit]
                assert base.config(cores).num_aiv == cores
                if op == 'combine':
                    assert plan.self_copy == (1 if cores >= 2*auxiliary_budget else 2)
                if op == 'weighted':
                    weight_cores = tier if ep in (8,16) else cores
                    assert plan.weight_mode == (2 if weight_cores > auxiliary_budget else 1)
        # Check QP reservations on both sides of the row-width boundaries.
        for ep in (2,4,8,16,32,48,64,128,256):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            mappings = set(base.reservation_spec().split(';'))
            for cores in (0, *range(2,65,2)):
                for size in (2,2046,2048,3072,4096,4098,5632,7168,8192,12288,12290,14336,32768):
                    for op in ('dispatch','combine','weighted'):
                        try:
                            plan = base.for_launch(cores,size,op,bf16=True)
                        except ValueError:
                            try: base.for_num_aiv(cores)
                            except ValueError: continue
                            raise
                        assert plan == base.for_launch(cores,size,op,bf16=True,expanded=True)
                        if size <= 5632:
                            reference = base.for_launch(cores,5632,op,bf16=True)
                            if ep == 8 and op == 'dispatch' and (cores or 32) >= 32 and size <= 4096:
                                assert reference.native_plan()[3:7] == [1,1,1,16]
                                reference = replace(reference, workers_per_peer=2)
                            assert plan == reference
                        assert f'rank:{plan.peers_per_worker}:{plan.workers_per_peer}:{plan.qps_per_worker}' in mappings
                        assert plan.send_workers <= (cores or 32)
                        assert plan.send_workers*plan.qps_per_worker <= 32
                        assert plan.peer_order == 0 and plan.peers_per_worker <= 32
    """)


def test_metadata_starvation_adjustment_preserves_low_core_and_unweighted_plans():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy

        for ep, dispatch, weighted in ((8,(2,2,1,32),(1,1,1,32)), (16,(2,1,1,16),(2,1,1,8))):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            before = base.signature()
            for size in (2048,5632,12288,14336):
                for op, expected in (('dispatch',dispatch),('weighted',weighted)):
                    plan = base.for_launch(16,size,op,bf16=True)
                    assert plan.native_plan()[:7] == [1,0,ep,*expected]
                    assert plan.send_workers == (7 if ep == 8 and op == 'weighted' else 8)
                    assert plan is base.for_launch(16,size,op,bf16=True)
                    if op == 'weighted':
                        assert plan.self_copy == 2
                        assert plan.weight_mode == 1
                    assert base.for_launch(16,size,op,bf16=True,expanded=True) == plan
                    for options in ({'v2':False}, {'bf16':False}):
                        old = base.for_launch(16,size,op,**{'bf16':True,**options})
                        assert old.send_workers == (14 if ep == 8 else 15)
                unweighted = base.for_launch(16,size,'combine',bf16=True)
                assert unweighted.send_workers == (7 if ep == 8 else 8)
                assert unweighted.self_copy == 1
            assert base.signature() == before
            assert base.config(16).num_aiv == 16

        for ep, dispatch, combine in (
            (4, (1,1,2,32), (1,2,1,32)),
            (8, (2,2,1,32), (1,1,1,32)),
            (16, (2,1,1,16), (2,1,1,8)),
            (32, (4,1,1,32), (4,1,1,32)),
            (64, (8,1,1,32), (8,1,1,32)),
            (128, (16,1,1,32), (16,1,1,32)),
        ):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            for op in ('dispatch','combine','weighted'):
                schedule = dispatch if op == 'dispatch' else combine
                for size in (2048,5632,12288,14336):
                    plan = base.for_launch(8,size,op,bf16=True)
                    assert plan.native_plan() == [1,0,min(ep,16),*schedule,2,int(op == 'weighted')]

        # EP64 dispatch retains eight senders throughout the supported core range.
        base = resolve_udma_policy(True,64,'udma',None,None,None,None,None)
        assert base.for_launch(16,5632,'dispatch',bf16=True).send_workers == 8
        assert base.for_launch(18,5632,'dispatch',bf16=True).send_workers == 8
        assert base.for_launch(20,5632,'dispatch',bf16=True).send_workers == 8
    """)


def test_combine_copy_uses_sender_and_spare_aivs_instead_of_fixed_core_count():
    run_host("""
        from dataclasses import replace
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        base = resolve_udma_policy(True,4,'udma',None,None,None,None,None)
        for cores in (20,32,48,64):
            plan = base.for_launch(cores,5632,'combine',bf16=True)
            assert plan.send_workers == 6 and plan.self_copy == 1
        assert base.for_launch(10,5632,'combine',bf16=True).self_copy == 2
        assert base.for_launch(14,5632,'combine',bf16=True).self_copy == 2
        assert base.for_launch(16,5632,'combine',bf16=True).self_copy == 1
        for ep in (4,8,16,32,64,128):
            policy = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            for cores in (8,20,32,48,64):
                for row_bytes in (2048,5632,12288):
                    plan = policy.for_launch(cores,row_bytes,'combine',bf16=True)
                    expected = 1 if min(cores,32)-plan.send_workers >= plan.send_workers else 2
                    if ep == 128 and cores >= 16:
                        expected = 2  # Fixed rank/P8/visit16, but never copy before sending.
                    assert plan.self_copy == expected
        # Two QPs still belong to one payload sender AIV.
        q2 = replace(base, workers_per_peer=1, qps_per_worker=2)
        plan = q2.for_launch(8,14336,'combine',bf16=True)
        assert plan.send_workers == 3 and plan.self_copy == 1
        # EP128 keeps the complete fixed candidate with larger core budgets.
        large = resolve_udma_policy(True,128,'udma',None,None,None,None,None)
        plan = large.for_launch(48,5632,'combine',bf16=True)
        assert plan.send_workers == 16 and plan.self_copy == 2
    """)


def test_ep128_defaults_preserve_fixed_candidate_across_shapes_and_budgets():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        base = resolve_udma_policy(True,128,'udma',None,None,None,None,None)
        before = base.signature()
        native = [1,0,16,8,1,1,16,2,0]
        assert (base.peers_per_worker, base.wqes_per_visit) == (8,16)
        for op in ('dispatch','combine','weighted'):
            for cores in (0,16,20,30,32,34,48,64):
                for size in (2048,5600,5632,5664,7168,8192,12288,14336):
                    plan = base.for_launch(cores,size,op,bf16=True)
                    assert plan.native_plan() == native
                    assert plan.send_workers == 16 and (plan.peer_order == 0 and plan.peers_per_worker <= 32)
                    assert plan is base.for_launch(cores,size,op,bf16=True)
            small = base.for_launch(8,5632,op,bf16=True)
            assert small.send_workers <= 8 and (small.peer_order == 0 and small.peers_per_worker <= 32)
            for ep in (64,256):
                other = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
                assert other.for_launch(32,5632,op,bf16=True).native_plan() != native
            for options in ({'bf16':False}, {'expanded':True}, {'v2':False}):
                assert base.for_launch(32,5632,op,**{'bf16':True,**options}).native_plan() == native
        assert base.signature() == before
    """)


def test_auto_rank_group_is_derived_from_ep_size():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        for ep, logical_group in ((2,2), (3,3), (4,4), (8,8), (12,4), (16,16),
                                  (24,8), (32,16), (64,16), (128,16), (256,16)):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            assert base.ranks_per_group == logical_group
            for hint in (1, logical_group, ep):
                policy = resolve_udma_policy(True,ep,'udma',None,None,None,hint,None)
                assert policy.signature() == base.signature()
                for cores in (8,32):
                    for op in ('dispatch','combine','weighted'):
                        plan = policy.for_launch(cores,5632,op,bf16=True)
                        assert plan.native_plan()[2] == logical_group
                        assert plan == base.for_launch(cores,5632,op,bf16=True)
    """)


def test_benchmark_reports_separate_launch_plans():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        sys.path.insert(0, 'benchmarks/clos')
        from bench_v2_bandwidth import effective_udma_config
        base = resolve_udma_policy(True,8,'udma',None,None,None,None,None)
        b = SimpleNamespace(udma_auto_policy=base, udma_schedule='peer',
            udma_dispatch_peer_order='rank',udma_combine_peer_order='rank',udma_ranks_per_group=8,
            udma_peers_per_group_per_worker=None,udma_workers_per_peer=2,udma_qps_per_worker=1)
        result = effective_udma_config(b,num_aiv=8,row_bytes=5632,bf16=True)
        plans = result['operation_plans']
        assert plans['dispatch']['qps_per_worker'] == 1
        assert plans['dispatch']['workers_per_peer'] == 2
        assert plans['weighted']['qps_per_worker'] == 1
        assert plans['weighted']['weight_mode'] == 1
        assert plans['combine']['self_copy'] == 2
        for early, chunk in ((False,0),(True,0),(False,32)):
            b._use_early_single_source_combine = early
            b._unpermute_pipeline_chunk_tokens = chunk
            for width in (1024,3072,5632):
                report = effective_udma_config(b,num_aiv=8,row_bytes=width,bf16=True,expanded=True)
                assert report['operation_plans'] == plans
    """)


@pytest.mark.parametrize("expand", [0, 1])
def test_benchmark_worker_reports_the_expand_mode_passed_to_dispatch(expand):
    run_host(
        f"expand = {expand}\n"
        + textwrap.dedent("""
        import os
        from dataclasses import asdict
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import Mock
        from deep_ep.backends import global_clos
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        sys.path.insert(0, 'benchmarks/clos')
        import bench_v2_bandwidth as bench

        class DispatchReached(Exception):
            pass

        policy = resolve_udma_policy(True,32,'udma',None,None,None,None,None)
        buffer = Mock(udma_auto_policy=policy)
        buffer.num_device_aiv = 48
        buffer._use_early_single_source_combine = False
        buffer._unpermute_pipeline_chunk_tokens = 0
        for name in ('schedule', 'dispatch_peer_order', 'combine_peer_order', 'ranks_per_group',
                     'peers_per_group_per_worker', 'workers_per_peer', 'qps_per_worker'):
            setattr(buffer, 'udma_' + name, None)
        buffer.dispatch.side_effect = DispatchReached
        global_clos.ElasticBuffer = Mock(return_value=buffer)
        dist = Mock(group=SimpleNamespace(WORLD=object()))
        dist.all_gather_object.side_effect = lambda items, value: items.__setitem__(slice(None), [value]*len(items))
        sys.modules.update({'torch.distributed': dist, 'torch_npu': Mock(), 'common': Mock(), 'profiling': Mock()})
        torch.distributed, torch.npu, torch.set_num_threads = dist, Mock(), Mock()
        bench.route_counts = bench.route_statistics = Mock(return_value={})
        bench.loaded_identity = bench.library_identity = Mock(return_value={})
        bench.byte_ledger = Mock(return_value={'official_logical_bytes_per_row': 0})
        tensor = Mock(**{'numel.return_value': 0, 'element_size.return_value': 2})
        tensor.to.return_value = tensor
        tensor.tolist.return_value = []
        golden = sys.modules['common']
        golden._make_topk_idx.return_value = tensor
        golden._make_weights.return_value = tensor
        golden._to_npu.return_value = tensor
        os.environ.update(RANK='0', WORLD_SIZE='32', LOCAL_RANK='0', LOCAL_WORLD_SIZE='8')
        with TemporaryDirectory() as output:
            args = bench.arguments(['--ep-size','32','--nnodes','4','--node-rank','0',
                                    '--master-addr','192.0.2.1','--run-id','expand-test','--hidden','2816','--aiv','32',
                                    '--dtypes','bf16','--expand',str(expand),'--output',str(Path(output))])
            try:
                bench.worker(args)
            except DispatchReached:
                actual = buffer.dispatch.call_args.kwargs['do_expand']
                assert actual is bool(expand)
                assert args.permute_aiv == args.unpermute_aiv == 48
                assert args.effective_udma_config['operation_plans'] == {
                    op: asdict(policy.for_launch(32,5632,op,bf16=True,expanded=actual and op == 'dispatch'))
                    for op in ('dispatch','combine','weighted')
                }
            else:
                raise AssertionError('worker never called dispatch')
    """)
    )


def test_reserved_native_masks_cover_all_supported_launch_owners(tmp_path):
    import shutil

    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++ compiler required for native schedule coverage")
    source = tmp_path / "schedule.cpp"
    source.write_text(
        r"""
        #include "common/udma_schedule.h"
        #include <cassert>
        using namespace ascend_deepep::udma;
        int main() {
            for (unsigned ep : {4U,8U,16U,32U,64U,128U})
              for (unsigned g : {1U,2U,4U,8U,16U,32U}) {
                if (g > ep) continue;
                for (unsigned rank=0; rank<ep; ++rank)
                  for (unsigned order=0; order==0; ++order)
                    for (unsigned p : {1U,2U,4U,8U,16U,32U}) {
                      unsigned owners=Workers(ep,p,order,g);
                      for (unsigned lanes : {1U,2U}) {
                        if (owners*lanes>32) continue;
                        for (unsigned owner=0; owner<owners; ++owner) {
                          unsigned count=WorkerCount(rank,ep,owner,p,order,g);
                          for (unsigned i=0; i<count; ++i) {
                            unsigned peer=WorkerPeer(rank,ep,owner,p,i,order,g);
                            assert(peer<ep && peer!=rank);
                            assert(Owner(rank,peer,ep,p,order,g)==owner);
                            auto mask=TuningPeerMask(rank,peer,ep,g);
                            assert(mask==TuningPeerMask(peer,rank,ep,g));
                            for (unsigned lane=0; lane<lanes; ++lane)
                              assert(mask & (1ULL << (owner*lanes+lane)));
                          }
                        }
                      }
                    }
              }
        }
    """.replace("#include <cassert>", "#include <cassert>\n#include <initializer_list>")
    )
    binary = tmp_path / "schedule"
    built = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(ROOT / "csrc/direct"), str(source), "-o", str(binary)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert built.returncode == 0, built.stdout + built.stderr
    try:
        subprocess.run([str(binary)], check=True, timeout=60)
    except OSError as exc:
        if getattr(exc, "winerror", None) == 4551:
            pytest.skip("compiled, but Windows application control blocked execution (4551)")
        raise


@pytest.mark.parametrize("fused", [False, True])
def test_fused_layout_is_buffer_local_and_forwarded_to_native(fused):
    run_host(f"""
        from deep_ep.backends.direct import elastic as e
        calls = []
        e._resolve_group_or_comm = lambda group, comm: (0, 2, group)
        e._validate_group_consensus = lambda *args: None
        e.get_global_comm_stream = lambda: None
        e.ElasticBuffer.barrier = lambda *args, **kwargs: None
        def bootstrap(*args, **kwargs):
            calls.append(kwargs)
            return [], 'test'
        e._prepare_shmem_bootstrap = bootstrap
        class Native:
            def __init__(self, *args):
                calls.append(args)
            def num_device_aiv(self):
                return 64
        e.get_native_class = lambda name: Native
        b = e.ElasticBuffer(object(), num_bytes=128 << 20, transport='udma',
                            udma_auto_policy=False, fused_layout_notify={fused!r},
                            udma_schedule="peer", udma_dispatch_peer_order="rank",
                            udma_combine_peer_order="rank", udma_workers_per_peer=1,
                            udma_qps_per_worker=1, udma_peers_per_worker=1, udma_wqes_per_visit=8)
        b._destroyed = True
        assert b.fused_layout_notify is {fused!r}
        assert calls[0]['fused_layout_notify'] is {fused!r}
        assert calls[1][20] is {fused!r}
        assert calls[0]['compact_dispatch_workspace'] is True and calls[1][22] is True
        try:
            b.fused_layout_notify = not {fused!r}
        except AttributeError:
            pass
        else:
            raise AssertionError('fusion must be immutable')
        for bad in (1, '1', None):
            try:
                e.ElasticBuffer(object(), fused_layout_notify=bad)
            except TypeError:
                pass
            else:
                raise AssertionError('non-bool fusion accepted')
    """)


def test_fused_layout_rank_disagreement_rejected_before_initialization():
    run_host("""
        from deep_ep.backends.direct import buffer as b
        b.load_native_module = lambda: SimpleNamespace(get_shmem_bootstrap=lambda key: (0, []))
        def gather(group, comm, size, value):
            options, state, uid = value
            peer = options[:-2] + (not options[-2], options[-1])
            return [value, (peer, state, uid)]
        b._bootstrap_all_gather = gather
        try:
            b._prepare_shmem_bootstrap(object(), None, 0, 2, 64 << 20, 'udma', False,
                                       'tcp://localhost:1234', fused_layout_notify=True)
        except ValueError as exc:
            assert 'same workspace' in str(exc)
        else:
            raise AssertionError('fusion rank mismatch accepted')
    """)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
@pytest.mark.parametrize("timeout", [None, 1, 900, 4294967])
def test_shmem_init_timeout_constructor_forwarding_and_validation(api, timeout):
    run_host(f"""
        from deep_ep.backends.direct import buffer as v1, elastic as v2
        m = v1 if {api!r} == 'Buffer' else v2
        cls = getattr(m, {api!r})
        calls = []
        m._resolve_group_or_comm = lambda group, comm: (0, 2, group)
        m.get_global_comm_stream = lambda: None
        v1._is_capturing = lambda: False
        v2._validate_group_consensus = lambda *args: None
        v2.ElasticBuffer.barrier = lambda *args, **kwargs: None
        def bootstrap(*args, **kwargs):
            calls.append(kwargs['shmem_init_timeout_secs'])
            return [], 'test'
        m._prepare_shmem_bootstrap = bootstrap
        class Native:
            def __init__(self, *args):
                calls.append(args[21])
            def num_device_aiv(self):
                return 64
        m.get_native_class = lambda _: Native
        options = dict(num_bytes=128 << 20, transport='udma', udma_auto_policy=False,
                       udma_schedule='peer', udma_dispatch_peer_order='rank',
                       udma_combine_peer_order='rank', udma_workers_per_peer=1, udma_qps_per_worker=1)
        if {api!r} == 'ElasticBuffer':
            options.update(udma_peers_per_worker=1, udma_wqes_per_visit=8)
        if {timeout!r} is not None:
            options['shmem_init_timeout_secs'] = {timeout!r}
        b = cls(object(), **options)
        b._destroyed = True
        expected = 600 if {timeout!r} is None else {timeout!r}
        assert calls == [expected, expected]
        assert b.shmem_init_timeout_secs == expected
        try:
            b.shmem_init_timeout_secs = 60
        except AttributeError:
            pass
        else:
            raise AssertionError('timeout must be read-only')
        for bad, error in [(True, TypeError), ('600', TypeError), (1.5, TypeError),
                           (None, TypeError), (0, ValueError), (-1, ValueError), (4294968, ValueError)]:
            try:
                cls(object(), shmem_init_timeout_secs=bad)
            except error:
                pass
            else:
                raise AssertionError('invalid timeout accepted')
    """)


@pytest.mark.parametrize("endpoint", [None, "tcp://localhost:1234"])
def test_shmem_init_timeout_rank_disagreement_rejected_before_uid(endpoint):
    run_host(f"""
        from deep_ep.backends.direct import buffer as b
        b.load_native_module = lambda: SimpleNamespace(get_shmem_bootstrap=lambda key: (0, []))
        def gather(group, comm, size, value):
            options, state, uid = value
            peer = options[:-1] + (options[-1] + 1,)
            return [value, (peer, state, uid)]
        b._bootstrap_all_gather = gather
        try:
            b._prepare_shmem_bootstrap(object(), None, 0, 2, 64 << 20, 'udma', False,
                                       {endpoint!r}, shmem_init_timeout_secs=600)
        except ValueError as exc:
            assert 'same workspace' in str(exc)
        else:
            raise AssertionError('timeout rank mismatch accepted')
    """)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
def test_notify_abort_and_collective_reinitialize(api):
    run_host(f"""
        from threading import Thread, Event
        from deep_ep import NotifyWaitAborted
        from deep_ep.backends.direct import buffer as v1, elastic as v2, api as public
        from deep_ep.backends.direct._lifecycle import raise_if_notify_aborted
        m = v1 if {api!r} == 'Buffer' else v2
        cls = getattr(public, {api!r})
        calls, natives = [], []
        group = object()
        m._resolve_group_or_comm = lambda group, comm: (0, 2, group)
        m.get_global_comm_stream = lambda: SimpleNamespace(synchronize=lambda: calls.append('sync'))
        v1._is_capturing = lambda: False
        v2._validate_group_consensus = lambda *args: None
        v2.ElasticBuffer.barrier = lambda *args, **kwargs: calls.append('barrier')
        def bootstrap(*args, **kwargs):
            calls.append('bootstrap')
            return [len(natives) + 1], 'same-group'
        m._prepare_shmem_bootstrap = bootstrap
        class Native:
            fail_destroy = False
            fail_init = False
            def __init__(self, *args):
                if Native.fail_init:
                    raise RuntimeError('injected init failure')
                self.args = args
                self.aborted = Event()
                natives.append(self)
                calls.append('init')
            def num_device_aiv(self):
                return 64
            def abort_host_wait(self):
                self.aborted.set()
            def destroy(self):
                calls.append('destroy')
                if self.fail_destroy:
                    raise RuntimeError('injected finalize failure')
        m.get_native_class = lambda _: Native
        options = dict(num_bytes=128 << 20, transport='udma', udma_auto_policy=False,
                       udma_schedule='peer', udma_dispatch_peer_order='rank',
                       udma_combine_peer_order='rank', udma_workers_per_peer=1, udma_qps_per_worker=1,
                       combine_notify=True, shmem_init_timeout_secs=900)
        if {api!r} == 'ElasticBuffer':
            options.update(udma_peers_per_worker=1, udma_wqes_per_visit=8)
        b = cls(group, **options)
        b.machine_type = 'global_clos'
        b.machine_selection = dict(machine_type='global_clos', source='explicit')
        old_native = b._native
        b.abort_host_wait()
        b.abort_host_wait()
        assert old_native.aborted.is_set()
        assert b.get_comm_stream() is b._communication_stream
        try:
            b.dispatch(None)
        except NotifyWaitAborted:
            pass
        else:
            raise AssertionError('aborted Buffer reused')
        try:
            b.combine(None, None)
        except NotifyWaitAborted:
            pass
        else:
            raise AssertionError('aborted Buffer accepted combine')
        if {api!r} == 'ElasticBuffer':
            old_token = b._handle_token
        c = b.reinitialize()
        assert c is not b and type(c) is cls and b._destroyed
        assert c.group is group and c.combine_notify and c.shmem_init_timeout_secs == 900
        assert c.machine_type == b.machine_type and c.machine_selection == b.machine_selection
        assert c.machine_selection is not b.machine_selection
        assert not c._host_wait_aborted and not c._native.aborted.is_set()
        assert calls.index('destroy') < calls.index('init', calls.index('init') + 1)
        assert old_native.args[:7] == c._native.args[:7]
        assert old_native.args[7] != c._native.args[7]  # fresh UID
        assert old_native.args[8:] == c._native.args[8:]
        if {api!r} == 'ElasticBuffer':
            assert c._handle_token is not old_token
            stale = object.__new__(v2.EPHandle)
            stale._buffer_token = old_token
            try:
                c._validate_handle(stale)
            except ValueError as exc:
                assert 'different ElasticBuffer' in str(exc)
            else:
                raise AssertionError('old handle accepted after reinitialization')
        try:
            b.reinitialize()
        except RuntimeError as exc:
            assert 'already replaced' in str(exc)
        else:
            raise AssertionError('old Buffer created a second replacement')
        # A failed teardown must not enter bootstrap or construct a new runtime.
        c._native.fail_destroy = True
        before = len(natives)
        try:
            c.reinitialize()
        except RuntimeError as exc:
            assert 'finalize failure' in str(exc)
        else:
            raise AssertionError('finalize failure swallowed')
        assert len(natives) == before and not c._destroyed
        c._native.fail_destroy = False
        # Simulate a host dispatch waiting in native code while a stop thread aborts.
        entered, errors = Event(), []
        before_stop = len(calls)
        def polling(obj):
            obj._ensure_alive()
            entered.set()
            assert obj._native.aborted.wait(5), 'stop thread could not abort'
            try:
                raise RuntimeError('[DEEPEP_NOTIFY_WAIT_ABORTED] test native wait')
            except Exception as exc:
                raise_if_notify_aborted(obj, exc)
                raise
        def worker():
            try:
                polling(c)
            except Exception as exc:
                errors.append(exc)
        thread = Thread(target=worker)
        thread.start()
        assert entered.wait(5)
        # Upper layer owns stop/join ordering. Do not destroy while polling runs.
        c.abort_host_wait()
        thread.join(5)
        assert not thread.is_alive() and len(errors) == 1
        assert isinstance(errors[0], NotifyWaitAborted)
        assert 'destroy' not in calls[before_stop:]
        # Failed reconstruction leaves the original object destroyed, never resurrected.
        Native.fail_init = True
        try:
            c.reinitialize()
        except RuntimeError as exc:
            assert 'init failure' in str(exc)
        else:
            raise AssertionError('init failure swallowed')
        assert c._destroyed
        Native.fail_init = False
        d = c.reinitialize()
        assert not d._destroyed and not d._host_wait_aborted
        d._destroy_for_reinitialize()
    """)


def test_v1_zero_copy_values_use_the_same_native_dispatch():
    run_host("""
        from contextlib import nullcontext
        from deep_ep.backends.direct import buffer as v1
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        v1._is_capturing = lambda: False
        v1._get_allocation_stream_id = lambda *_: None
        v1._use_comm_stream_after_dependency = lambda *_: nullcontext()
        v1._record_recv_outputs_on_current_stream = lambda *_: None
        x = SimpleNamespace(size=lambda dim: (16, 1536)[dim], element_size=lambda: 1)
        scales, recv, recv_scales = object(), object(), object()
        calls = []
        def native(*args):
            calls.append(args)
            return recv, recv_scales, None, None, [], None, None, None, x, None, None
        buf = SimpleNamespace(_ensure_alive=lambda: None, _communication_stream=None,
            num_max_tokens_per_rank=16, rank=0, _finish_comm_event=lambda *_: None,
            _udma_auto_policy=resolve_udma_policy(True, 8, 'udma', None, None, None, None, None),
            _native=SimpleNamespace(intranode_dispatch_with_plan=native))
        layout = dict(num_tokens_per_rank=object(), num_tokens_per_expert=object(), is_token_in_rank=object())
        for kwargs in ({}, {'zero_copy': False}, {'zero_copy': True}):
            fresh = v1.Buffer.dispatch(buf, (x, scales), **layout, **kwargs)
            cached = v1.Buffer.dispatch(buf, (x, scales), handle=fresh[4], **kwargs)
            assert fresh[0] == cached[0] == (recv, recv_scales)
        assert len(calls) == 6
        assert calls[:2] == calls[2:4] == calls[4:]
        try:
            v1.Buffer.dispatch(buf, (x, scales), zero_copy=1, **layout)
        except TypeError as exc:
            assert 'zero_copy' in str(exc)
        else:
            raise AssertionError('non-boolean zero_copy accepted')
        assert len(calls) == 6
    """)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
def test_local_abort_is_instance_scoped_and_skips_collectives(api):
    run_host(f"""
        import pytest
        from deep_ep.backends.direct import api as public, buffer as v1
        from deep_ep.backends.direct.resources import Slot, SlotState

        class Native:
            def __init__(self):
                self.calls = 0
                self.live = True
                self.fail = None
            def abort_local(self):
                self.calls += 1
                if self.fail == 'preflight':
                    raise RuntimeError('unsupported SDK or wrong context')
                self.live = False
                if self.fail:
                    raise RuntimeError('local teardown incomplete')
            def local_abort_started(self):
                return not self.live
            def destroy(self):
                raise AssertionError('collective teardown was called')

        def create():
            b = object.__new__(getattr(public, {api!r}))
            b._native = Native()
            b._destroyed = False
            b.explicitly_destroy = True
            b._communication_stream = object()  # no synchronize method
            if {api!r} == 'Buffer':
                from threading import RLock
                b._lock = RLock()
                b._slot = Slot(owner=b, native_resources=b._native)
                b._slot.acquire()
                b._slot.hold(object())
                b._failed_event_tensors = (object(),)
            else:
                b.runtime = b._native
            return b

        v1._is_capturing = lambda: False
        a, b = create(), create()
        first, second = a._native, b._native
        first.fail = 'preflight'
        with pytest.raises(RuntimeError, match='wrong context'):
            a.abort_local()
        assert not a._destroyed and a._native is first
        first.fail = None
        a.abort_local()
        a.abort_local()
        assert first.calls == 2 and second.calls == 0 and second.live
        assert a._destroyed and a._native is a._communication_stream is None
        if {api!r} == 'Buffer':
            assert a._slot.state is SlotState.FREE and not a._slot.held_resources
        else:
            assert a.runtime is None
        with pytest.raises(RuntimeError, match='recovered group'):
            a.reinitialize()
        with pytest.raises(RuntimeError, match='destroyed'):
            a.get_comm_stream()

        second.fail = 'cleanup'
        with pytest.raises(RuntimeError, match='teardown incomplete'):
            b.abort_local()
        assert b._destroyed and b._native is second
        with pytest.raises(RuntimeError, match='incomplete local abort'):
            b.destroy()
        with pytest.raises(RuntimeError, match='recovered group'):
            b.reinitialize()
        second.fail = None
        b.abort_local()
        assert second.calls == 2 and b._native is None
    """)


@pytest.mark.parametrize("api", ["v1", "v2_host_entry", "v2_with_handle"])
def test_dispatch_cancellation_without_operation_lock(api):
    run_host(f"""
        import os
        from contextlib import nullcontext
        from deep_ep import NotifyWaitAborted
        from deep_ep.backends.direct import buffer as v1, elastic as v2
        from deep_ep.backends.direct.config import Config
        m = v1 if {api!r} == 'v1' else v2
        cls = m.Buffer if {api!r} == 'v1' else m.ElasticBuffer
        b = object.__new__(cls)
        def forbidden_lock(*args, **kwargs):
            raise AssertionError('dispatch acquired a lifecycle lock')
        b._lifecycle_lock = SimpleNamespace(acquire=forbidden_lock)
        b._destroyed = False
        b._host_wait_aborted = False
        b._failed_event_tensors = None
        b._communication_stream = None
        b._udma_auto_policy = None
        x = SimpleNamespace(size=lambda dim: (16, 2816)[dim], element_size=lambda: 2)
        error = RuntimeError('ordinary native timeout')
        calls = []
        def dispatch(*args):
            calls.append(args)
            raise error
        b._native = SimpleNamespace(intranode_dispatch_with_plan=dispatch,
            intranode_dispatch_from_topk=dispatch, intranode_dispatch_with_handle=dispatch,
            get_dispatch_layout_v2_simt=lambda *a: (object(), None, object(), object()))
        m._get_allocation_stream_id = lambda *a: None
        if {api!r} == 'v1':
            b._num_max_tokens_per_rank = 16
            b.transport = 'mte'
            b.group_size = 2
            v1._is_capturing = lambda: False
            v1._use_comm_stream_after_dependency = lambda *a: nullcontext()
            options = dict(config=Config(8), num_tokens_per_rank=object(),
                           num_tokens_per_expert=object(), is_token_in_rank=object())
        else:
            b.num_max_tokens_per_rank = 16
            os.environ['DEEPEP_CLOS_DISPATCH_HOST_ENTRY'] = '1' if {api!r} == 'v2_host_entry' else '0'
            os.environ['DEEPEP_CLOS_V2_SIMT_LAYOUT'] = '1'
            b.transport = 'udma'
            b._udma_schedule = 'peer'
            b.use_fp8_dispatch = b.allow_hybrid_mode = False
            b._fused_layout_notify = False
            b._udma_config = Config(8)
            b.group = object()
            b.num_ranks, b.num_device_aiv = 2, 64
            b.hidden, b.num_topk = 2816, 8
            b.num_bytes = 128 << 20
            b.get_buffer_size_hint = lambda *a: 1
            v2._validate_dispatch_scope = lambda *a: None
            v2._validate_dispatch_tensors = lambda *a: None
            v2._try_record_event = lambda *a: None
            v2._use_stream_after_event = lambda *a: nullcontext()
            v2.load_native_module = lambda: SimpleNamespace(dispatch_host_entry_version=1, v2_simt_layout_version=1)
            options = dict(topk_idx=SimpleNamespace(size=lambda dim: (16, 8)[dim]),
                           num_experts=256, num_sms=8, notify_num_sms=8, do_expand=False)
        try:
            b.dispatch(x, **options)
        except RuntimeError as exc:
            assert exc is error, repr(exc)
        else:
            raise AssertionError('ordinary native failure swallowed')
        assert len(calls) == 1 and not b._host_wait_aborted
        error = RuntimeError('[DEEPEP_NOTIFY_WAIT_ABORTED] cancelled')
        try:
            b.dispatch(x, **options)
        except NotifyWaitAborted as exc:
            assert exc.__cause__ is error
        else:
            raise AssertionError('native cancellation was not translated')
        assert len(calls) == 2 and b._host_wait_aborted
        try:
            b.dispatch(x, **options)
        except NotifyWaitAborted:
            pass
        else:
            raise AssertionError('aborted Buffer reused')
        assert len(calls) == 2
        assert b.get_comm_stream() is None
        sync = []
        if {api!r} == 'v1':
            b._native.barrier = lambda: sync.append('barrier')
            b.barrier()
            assert sync == ['barrier']
        else:
            v2._current_npu_stream = lambda: None
            v2._synchronize_npu_device = lambda: sync.append('sync')
            b._native.elastic_barrier = lambda cores: sync.append(('barrier', cores))
            b.barrier(use_comm_stream=False, with_cpu_sync=True)
            assert sync == ['sync', ('barrier', 1), 'sync']
        assert b._host_wait_aborted
        b._destroyed = True
    """)


def test_notify_abort_exception_is_available_without_torch():
    run_host(
        """
        import sys
        from deep_ep import NotifyWaitAborted
        assert issubclass(NotifyWaitAborted, RuntimeError)
        assert 'torch' not in sys.modules
    """,
        dtypes=False,
    )
