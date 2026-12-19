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
        # MiB per rank. V1 with a known route width matches V2 peer UDMA.
        unknown = 936 if config._MAX_NUM_AIV == 64 else 930
        for world, hidden, topk, fp8, mte, udma, fixed in [
            (8, 1536, 8, False, 100, 98, 98), (8, 1536, 8, True, 98, 98, 98),
            (64, 1536, 8, False, 794, 98, 778), (64, 1536, 8, True, 778, 182, 778),
            (64, 128, 8, True, 188, 182, 182), (64, 1536, 0, True, 900, 402, unknown),
        ]:
            token = fixed if topk else 802
            assert direct._v2_size_hint(world, 4096, hidden, topk, fp8, "udma", "token") == token << 20
            for machine, expected in [('mesh_pcie', mte), ('global_clos', udma)]:
                size = public.ElasticBuffer.get_buffer_size_hint(world, 4096, hidden, topk, fp8, machine_type=machine)
                assert size == expected << 20, (machine, world, hidden, topk, fp8, size)
                width = topk or (128 if machine == "mesh_pcie" else 32)
                slots = world if machine == "mesh_pcie" else min(world, width)
                assert size >= slots * 4096 * (hidden * 2 + width * 4)
                v1_size = Config(8).get_nvl_buffer_size_hint(hidden * (1 if fp8 else 2), world, 4096,
                    num_topk=topk, use_fp8_dispatch=fp8, machine_type=machine)
                assert v1_size == (expected if topk or machine == "mesh_pcie" else fixed) << 20
                assert Config(32).get_scaleup_buffer_size_hint(hidden * 2, world, 4096) >= size
        config._MAX_NUM_AIV = 64
        for world, bf16, fp8, default, k64, k128 in [
            (256, 1798, 2854, 7234, 14594, 29698), (512, 1800, 5700, 7236, 14596, 29700),
        ]:
            hint = public.ElasticBuffer.get_buffer_size_hint
            assert hint(world, 16384, 7168, machine_type="global_clos") == default << 20
            for k, use_fp8, mib in [(8, False, bf16), (8, True, fp8), (0, False, default),
                                    (32, False, default), (64, False, k64), (128, False, k128)]:
                size = public.ElasticBuffer.get_buffer_size_hint(
                    world, 16384, 7168, k, use_fp8, machine_type="global_clos")
                assert size == mib << 20, (world, k, use_fp8, size)
                if k:
                    v1 = Config(8).get_nvl_buffer_size_hint(7168 if use_fp8 else 14336, world, 16384,
                        num_topk=k, use_fp8_dispatch=use_fp8, machine_type="global_clos")
                    assert v1 == size
    """)


@pytest.mark.parametrize("world", [128, 512])
def test_cached_workspace_covers_channel_padding_and_both_index_widths(world):
    run_host(f"""
        from deep_ep.backends.direct import config as c
        world, topk = {world}, 16
        for index_bytes in (4, 8):
            c.topk_idx_bytes = index_bytes
            for max_channels in (48, 64):
                c._MAX_NUM_AIV = max_channels
                for tokens in (1, 7, 17, 65, 513, 4096):
                    def hint(transport):
                        return c._direct_buffer_size_hint(world, tokens, 32, 32, topk,
                            reserve_scales=False, transport=transport)
                    udma = hint("udma")
                    assert hint(None) == max(udma, hint("mte"))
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
            num_bytes=128 << 20, num_device_aiv=64, get_theoretical_num_sms=no_estimate,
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
        from deep_ep.backends.direct import buffer as v1
        m.load_native_module = v1.load_native_module = lambda: SimpleNamespace(
            dispatch_notify_cores_version=1, dispatch_metadata_output_version=2)
        m._get_allocation_stream_id = lambda _: 0
        m._try_record_event = lambda _: None
        m._use_stream_after_event = lambda *a: nullcontext()
        m.torch = torch
        torch.empty = lambda *a, **k: object()
        x = SimpleNamespace(size=lambda dim: (129, 2816)[dim], element_size=lambda: 2,
                            dtype='torch.bfloat16', device='npu:0')
        topk = SimpleNamespace(size=lambda dim: (129, 8)[dim], shape=(129, 8), new_empty=lambda shape: object())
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
            num_ranks=8, hidden=2816, num_topk=8, num_bytes=128 << 20, num_device_aiv=64,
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
        # The last call inherits 32 AIVs and reuses the previous resolved Config.
        assert m._dispatch_config.cache_info().hits == 1
        assert m._dispatch_config.cache_info().misses == 3
        if {expanded}:
            handle._permute_layout = (object(), object(), object(), [200])
            handle.num_expanded_tokens = 200
            obj._native.intranode_dispatch_with_plan = lambda *a: (
                x, None, None, weights, [], *layout[:4], layout[5], plan, None)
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
        b._finish_comm_event = lambda *a, **kw: "event"
        m._validate_combine_tensors = lambda *a: None
        m._get_allocation_stream_id = lambda *a: None
        m._try_record_event = lambda *a: None
        m._use_stream_after_event = lambda *a: nullcontext()
        m._record_recv_outputs_on_current_stream = lambda *a: None
        layout = tuple(object() for _ in range(6))
        h = SimpleNamespace(num_sms=48, do_expand=False, _dispatch_layout=layout,
                            num_max_tokens_per_rank=128, _combine_plan=object(), _route_topk=3)
        for opts, expected in [({}, (48,48)),
                ({'combine_num_sms':8}, (8,48)),
                ({'reduce_num_sms':8}, (48,8)),
                ({'num_sms':48,'combine_num_sms':20,'reduce_num_sms':8}, (20,8)),
                ({'combine_num_sms':64,'reduce_num_sms':16}, (64,16))]:
            assert b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h, **opts) == ("out", None, "event")
            assert (calls[-1][8], calls[-1][-5]) == expected
            assert calls[-1][-3:] == (layout[1], h._combine_plan, 3)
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
        assert (calls[-1][8], calls[-1][-5]) == (8,16)
        for cores in (2, 8, 32, 48, 64):
            b.combine(SimpleNamespace(size=lambda dim: (128,2816)[dim], element_size=lambda: 2, dtype="torch.bfloat16"), h,
                      combine_num_sms=8, reduce_num_sms=16, unpermute_num_sms=cores)
            assert aggregates[-1][4] == cores
            assert (calls[-1][8], calls[-1][-5]) == (8,16)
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
        b._finish_comm_event = lambda *a, **kw: None
        x = SimpleNamespace(size=lambda dim: (128,2816)[dim],element_size=lambda:2,dtype='torch.bfloat16')
        h = SimpleNamespace(num_sms=32,do_expand=True,num_max_tokens_per_rank=128,
            _combine_plan=object(),_route_topk=2,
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
                    assert calls[-1][-4] == expected.native_plan()
                    assert calls[-1][-3:] == (h._dispatch_layout[1], h._combine_plan, 2)
                    assert events == ['unpermute','begin']
                    assert calls[-1][15:19] == (None, None, None, 0)
        b._destroyed = True
    """)


def test_theoretical_communication_count_can_be_launched():
    run_host("""
        from deep_ep.backends.direct.elastic import ElasticBuffer, _validate_num_sms
        for overlap in (True,False):
            for available in (6,7,8,9,16,48,64):
                b = SimpleNamespace(num_ranks=4,num_device_aiv=available,prefer_overlap_with_compute=overlap)
                try:
                    result = ElasticBuffer.get_theoretical_num_sms(b,256,1,nvlink_gbs=1)
                except RuntimeError as exc:
                    assert available < 8 and 'at least 8' in str(exc)
                else:
                    _validate_num_sms(result,available)
                    assert result == (8 if overlap else available - available % 2)
    """)


def test_dispatch_config_cache_keys_include_both_tuning_values():
    run_host("""
        from deep_ep.backends.direct.elastic import _dispatch_config
        first = _dispatch_config(32, 1, 16)
        assert _dispatch_config(32, 4, 16).udma_peers_per_worker == 4
        assert _dispatch_config(32, 1, 8).udma_wqes_per_visit == 8
        assert _dispatch_config(32, 1, 16) is first
        try:
            _dispatch_config(32, True, 16)
        except TypeError:
            pass
        else:
            raise AssertionError("bool must not reuse the cached integer key")
    """)


def test_launch_profiles_are_immutable_cached_and_ep_scoped():
    run_host("""
        from dataclasses import FrozenInstanceError
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy

        # Independent references for low/high dispatch and low/high combine.
        for ep, d8, d32, c8, c32 in (
            (4, (1,1,2,32), (1,2,1,32), (1,2,1,32), (1,2,1,32)),
            (8, (2,2,1,32), (1,1,1,16), (1,1,1,32), (1,1,1,32)),
            (16,(2,1,1,16), (4,2,1,16), (2,1,1,8),  (2,1,1,8)),
            (32,(4,1,1,32), (4,1,1,32), (4,1,1,32), (4,1,1,32)),
            (64,(8,1,1,32), (8,1,1,32), (8,1,1,32), (4,1,1,32)),
            (128,(16,1,1,32),(8,1,1,16),(16,1,1,32),(8,1,1,16)),
            (256,(32,1,1,32),(16,1,1,16),(32,1,1,32),(16,1,1,16)),
        ):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            before = base.signature()
            for cores in (0,*range(8,65,2)):
                high = (cores or 32) >= (16 if ep >= 128 else 32)
                dispatch, combine = (d32,c32) if high else (d8,c8)
                if ep == 8 and cores == 12:
                    dispatch = (1,1,1,32)
                for op in ('dispatch','combine','weighted'):
                    args = (cores,5632,op)
                    plan = base.for_launch(*args,bf16=True)
                    assert plan is base.for_launch(*args,bf16=True)
                    expected = dispatch if op == 'dispatch' else combine
                    assert plan.native_plan()[:7] == [1,0,min(ep,16),*expected]
                    assert plan.weight_mode == int(op == 'weighted')
                    assert base.config(cores).num_aiv == cores
            assert base.signature() == before
            try: plan.peers_per_worker = 8
            except FrozenInstanceError: pass
            else: raise AssertionError('mutable launch policy')
    """)


def test_rank_plans_consistent_across_dtype_api_expansion_and_width_boundaries():
    run_host("""
        from dataclasses import replace
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        for ep in (2,4,8,16,32,48,64,128,256,512):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            for cores in (0,8,10,12,14,16,18,30,32,34,48,64):
                for op in ('dispatch','combine','weighted'):
                    anchor = base.for_launch(cores,5632,op,bf16=True)
                    for h in (1,512,1024,1536,2047,2048,2049,2816,3584,4095,4096,4097,6144,6145,7168,8192,16384,32768):
                        expected = anchor
                        if ep == 8 and op in ('dispatch','combine') and (cores or 32) >= 32 and h <= 2048:
                            expected = replace(anchor,workers_per_peer=2)
                        if ep == 16 and op == 'dispatch' and h <= 2048:
                            high = (cores or 32) >= 32
                            expected = replace(anchor,peers_per_worker=2,workers_per_peer=2 if high else 1,
                                               qps_per_worker=1,wqes_per_visit=16 if high else 32)
                            assert expected.send_workers == (16 if high else 8)
                        for width in (1,2) if op == 'dispatch' else (2,):
                            for v2,expand in ((True,False),(True,True),(False,False)):
                                plan = base.for_launch(cores,h*width,op,element_bytes=width,v2=v2,expanded=expand)
                                udma = v2 or (ep == 8 and cores == 8 and h <= 2048)
                                assert plan == (expected if udma else replace(expected,weight_mode=0)), (ep,h,cores,op)
    """)


def test_core_tiers_preserve_actual_budgets_and_capacity():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        for ep in range(2,513):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            reachable = set()
            previous = {}
            for cores in range(8,65,2):
                for op, size in (('dispatch',4096),('dispatch',4098),('combine',4096),('combine',5632),('weighted',12288)):
                    plan = base.for_launch(cores,size,op,bf16=True)
                    assert plan.send_workers <= cores and plan.send_workers*plan.qps_per_worker <= 32
                    assert plan.peer_order == 0 and plan.peers_per_worker <= (32 if ep <= 257 else 64)
                    if plan.send_workers < previous.get((op,size),0):
                        assert ep == 8 and op == 'dispatch' and (cores == 12 or (cores == 32 and size == 4098))
                        assert plan.send_workers == 7
                    previous[op,size] = plan.send_workers
                    reachable.add(f'rank:{plan.peers_per_worker}:{plan.workers_per_peer}:{plan.qps_per_worker}')
                    if cores > 32:
                        assert plan == base.for_launch(32,size,op,bf16=True)
            assert set(base.reservation_spec().split(';')) == reachable
            if ep == 16:
                assert reachable == {'rank:2:1:1','rank:2:2:1','rank:4:2:1'}
    """)


def test_ep512_reserves_only_eight_and_thirty_two_sender_plans():
    run_host("""
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        base = resolve_udma_policy(True,512,'udma',None,None,None,None,None)
        before = base.signature()
        assert base.reservation_spec() == 'rank:16:1:1;rank:64:1:1'
        for cores in (8, 16, 32, 24, 30, 0, 64, 8):
            senders, peers = (8, 64) if 0 < cores < 32 else (32, 16)
            assert base.config(cores).udma_peers_per_worker == peers
            for op in ('dispatch', 'combine', 'weighted'):
                copy = 1 if op == 'combine' and 16 <= cores < 32 else 2
                for v2, expanded in ((False, False), (True, False), (True, True)):
                    plan = base.for_launch(cores, 14336, op, v2=v2, expanded=expanded)
                    assert plan.native_plan() == [1,0,16,peers,1,1,32,copy,int(v2 and op == 'weighted')]
                    assert plan.send_workers == senders
        assert base.signature() == before
        try: resolve_udma_policy(True,513,'udma',None,None,None,None,None)
        except ValueError: pass
        else: raise AssertionError('unreachable shared-Jetty world accepted')
    """)


def test_ep512_bandwidth_launch_on_16_and_8_device_nodes():
    run_host("""
        sys.path.insert(0, 'benchmarks/clos')
        import bench_v2_bandwidth as bench
        for nodes, local in ((32, 16), (64, 8)):
            options = ['--ep-size','512','--node-rank',str(nodes-1),'--master-addr','192.0.2.1',
                       '--run-id','ep512','--aiv','8','16','32']
            if nodes == 64:
                options.extend(['--nnodes','64'])
            args = bench.arguments(options)
            assert args.nnodes == nodes and bench.local_world_size(args) == local
            for aiv in args.aiv:
                case = dict(name=f'ep512_{aiv}', aiv=aiv, dtype='bf16', expand=1)
                cmd = bench.worker_command(args, case, args.output)
                assert f'--nproc-per-node={local}' in cmd and f'--node-rank={nodes-1}' in cmd
                assert cmd[cmd.index('--aiv') + 1] == str(aiv)
                assert cmd[cmd.index('--ep-size') + 1] == '512'
    """)


def test_v1_bandwidth_forwards_stage_cores_and_reports_the_actual_sender_plan():
    run_host("""
        from dataclasses import asdict
        from deep_ep.backends.direct.config import Config
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        sys.path.insert(0, 'benchmarks/clos')
        import bench_v1_bandwidth as bench
        options = ['--ep-size','512','--node-rank','31','--master-addr','192.0.2.1',
                   '--run-id','split','--aiv','32','--notify-aiv','16','--combine-aiv','8','--reduce-aiv','16']
        args = bench.arguments(options)
        case = dict(name='bf16_expand1_aiv32', aiv=32, dtype='bf16', expand=1)
        cmd = bench.shared.worker_command(args, case, args.output, entrypoint=bench.__file__)
        worker = bench.arguments(cmd[cmd.index('--worker'):])
        assert (worker.api, worker.aiv, worker.notify_aiv, worker.combine_aiv, worker.reduce_aiv) == ('v1',[32],16,8,16)
        policy = resolve_udma_policy(True,512,'udma',None,None,None,None,None)
        def layout(idx, experts, **kwargs):
            assert kwargs['config'].num_aiv == 32 and kwargs['async_finish']
            return 'counts', None, 'experts', 'mask', 'layout-ready'
        def dispatch(x, **kwargs):
            assert kwargs['config'].num_aiv == 32
            if 'handle' in kwargs:
                assert kwargs['handle'] == 1 and 'notify_num_sms' not in kwargs
            else:
                assert kwargs['notify_num_sms'] == 16 and kwargs['previous_event'] == 'layout-ready'
            return x, 'idx','weights',[1],1,'dispatch-ready'
        def permute(x, **kwargs):
            assert 'config' not in kwargs and kwargs['previous_event'] == 'dispatch-ready'
            return x, None, 2, 'expanded'
        def aggregate(x, handle, **kwargs):
            assert 'config' not in kwargs and 'combine_num_sms' not in kwargs
            return x, kwargs['expanded_values'], 'ready'
        def combine(x, handle, **kwargs):
            assert kwargs['config'].num_aiv == 32 and kwargs['previous_event'] == 'ready'
            assert (kwargs['combine_num_sms'],kwargs['reduce_num_sms']) == (8,16)
            return x, kwargs['topk_weights'], 'combined'
        b = SimpleNamespace(udma_auto_policy=policy,udma_schedule='peer',udma_dispatch_peer_order='rank',
            udma_combine_peer_order='rank',udma_ranks_per_group=16,udma_peers_per_group_per_worker=None,
            udma_workers_per_peer=1,udma_qps_per_worker=1,unpermute=aggregate,combine=combine,
            get_dispatch_layout=layout,dispatch=dispatch,permute=permute)
        for cores in (48,64):
            b.num_device_aiv = cores
            bench.shared.configure_local_cores(worker,b)
            assert worker.permute_aiv == worker.unpermute_aiv == cores
        config = Config(32)
        ops = bench.V1Operations(b,config,None,None,512,True,notify_aiv=worker.notify_aiv,
                                 combine_aiv=worker.combine_aiv,reduce_aiv=worker.reduce_aiv)
        assert ops.dispatch('x')[-1] == ops.dispatch('x', (1,2))[-1] == 'expanded'
        assert ops.combine('x', (1,2), 'weights')[1] == ('x','weights','combined')
        plans = bench.shared.effective_udma_config(b,config,row_bytes=14336,bf16=True,v2=False,
            combine_aiv=worker.combine_aiv)['operation_plans']
        for op,cores in [('dispatch',32),('combine',8),('weighted',8)]:
            assert plans[op] == asdict(policy.for_launch(cores,14336,op,v2=False))
    """)


def test_v1_v2_bandwidth_rendezvous_precedes_every_profile_and_caller_sample():
    run_host("""
        from contextlib import nullcontext
        from pathlib import Path
        from deep_ep.backends.direct import elastic
        sys.path.insert(0, 'benchmarks/clos')
        import bench_v2_bandwidth as bench
        log = []
        torch.distributed = sys.modules['torch.distributed'] = SimpleNamespace(barrier=lambda: None)
        torch.npu = SimpleNamespace(synchronize=lambda: None, Event=lambda **kw: SimpleNamespace(
            record=lambda: log.append('timer'), synchronize=lambda: None, elapsed_time=lambda end: .01))
        elastic._current_npu_stream = lambda: 'compute'
        elastic._use_comm_stream = lambda stream: nullcontext()
        elastic.EventHandle = lambda stream: SimpleNamespace(current_stream_wait=lambda: log.append(stream))
        elastic._synchronize_npu_device = lambda: log.append('sync')
        buffer = SimpleNamespace(_ensure_alive=lambda **kw: None, _communication_stream='comm',
            _native=SimpleNamespace(elastic_barrier=lambda cores: log.append(('barrier', cores))))
        bench.L2CacheFlush = lambda *args: lambda: log.append('flush')
        bench.write_json = lambda *args: None
        from deep_ep.backends.direct import _native
        native = SimpleNamespace(last_dispatch_channel_metadata=lambda: native.options is not None,
                                 last_dispatch_metadata_options=lambda: native.options)
        _native.load_native_module = lambda: native
        bench.byte_ledger = lambda *args, **kw: {}
        def profile(rank, args, op, fn, **kwargs):
            assert kwargs['synchronize_each_iteration']
            kwargs['before_iteration']()
            log.append('marker')
            fn()
        sys.modules['profiling'] = SimpleNamespace(_profile_operator=profile)
        def parse(*args, **kwargs):
            assert kwargs['all_rank_sync_each_iteration'] and kwargs['api'] == api
            assert (kwargs['notify_aiv'],kwargs['permute_aiv'],kwargs['unpermute_aiv']) == (32,64,64)
            return dict(sampling={})
        bench.parse_profile_collective = parse
        def launch(op):
            native.options = metadata_options.get(op)
            log.append(op)
        ops = {op:(lambda op=op: launch(op)) for op in
            ('dispatch','cached-dispatch','cached-dispatch-weighted','combine_unweighted','combine_weighted')}
        prep = ['flush','compute','sync',('barrier',1),'sync','comm']
        for api, fresh_options, storage in [
            ('v1', 8, 'shmem'), ('v2', 10, 'shmem'), ('v2', 2, 'tensor'), ('v1', None, None)
        ]:
            metadata_options = {'dispatch': fresh_options, 'cached-dispatch-weighted': 1}
            args = bench.arguments(['--aiv','8','--warmup','1','--iterations','1'])
            args.api, args.num_aiv, args.dtype = api, 8, 'bf16'
            args.permute_aiv = args.unpermute_aiv = 64
            log.clear()
            samples = bench.measure_operators(args,buffer,ops,lambda x:x,None,0,0,Path('.'),8)
            assert samples['dispatch']['metadata_pack_storage'] == storage
            assert samples['cached-dispatch-weighted']['metadata_pack_storage'] == 'shmem'
            assert samples['cached-dispatch']['metadata_pack_storage'] is None
            assert samples['combine_weighted']['metadata_pack_storage'] is None
            assert log == [item for op in ops for item in
                (*prep,'marker',op, *prep,op, *prep,'timer',op,'timer')]
    """)


def test_benchmark_reports_auto_weight_transport_and_hidden_boundaries():
    run_host("""
        from dataclasses import asdict
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        sys.path.insert(0, 'benchmarks/clos')
        from bench_v2_bandwidth import effective_udma_config

        for ep in (8,16,32,64):
            base = resolve_udma_policy(True,ep,'udma',None,None,None,None,None)
            buffer = SimpleNamespace(udma_auto_policy=base, udma_schedule='peer',
                udma_dispatch_peer_order='rank',udma_combine_peer_order='rank',
                udma_ranks_per_group=min(ep,16),udma_peers_per_group_per_worker=None,
                udma_workers_per_peer=1,udma_qps_per_worker=1)
            for cores in (8,12,32,64):
                for h in (1536,2048,2049,2816,4096,6144,7168):
                    for v2 in (False,True):
                        for width in (1,2):
                            report = effective_udma_config(buffer,num_aiv=cores,row_bytes=h*width,
                                bf16=width==2,v2=v2,combine_row_bytes=h*2)
                            plans = report['operation_plans']
                            for op in ('dispatch','combine','weighted'):
                                assert plans[op] == asdict(base.for_launch(cores,h*2,op,bf16=True,v2=v2))
                            assert plans['weighted']['weight_mode'] == int(v2 or (ep == 8 and cores == 8 and h <= 2048))
                            if ep == 8 and cores >= 32:
                                assert plans['combine']['workers_per_peer'] == (2 if h <= 2048 else 1)
                                assert plans['weighted']['workers_per_peer'] == 1
                                assert plans['combine']['wqes_per_visit'] == 32
                            if ep == 64:
                                assert plans['weighted']['wqes_per_visit'] == 32
    """)


def test_combine_copy_uses_sender_and_spare_aivs_instead_of_fixed_core_count():
    run_host("""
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
        # EP4 low-core dispatch uses two QPs per sender, including wide rows.
        plan = base.for_launch(8,14336,'dispatch',bf16=True)
        assert plan.send_workers == 3 and plan.qps_per_worker == 2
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
        assert (base.peers_per_worker, base.wqes_per_visit) == (8,16)
        for op in ('dispatch','combine','weighted'):
            native = [1,0,16,8,1,1,16,2,int(op == 'weighted')]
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
                expected = native if options.get('v2',True) else [*native[:-1],0]
                assert base.for_launch(32,5632,op,**{'bf16':True,**options}).native_plan() == expected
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
        assert len(calls[1]) == 22 and calls[1][21] == 600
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


def test_v1_simt_layout_and_notify_channels_follow_independent_budgets():
    run_host("""
        from contextlib import nullcontext
        from deep_ep.backends.direct import buffer as v1
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        v1._is_capturing = lambda: False
        v1._get_allocation_stream_id = lambda *_: None
        v1._use_comm_stream_after_dependency = lambda *_: nullcontext()
        v1._record_recv_outputs_on_current_stream = lambda *_: None
        x = SimpleNamespace(size=lambda dim: (17, 4096)[dim], element_size=lambda: 2)
        idx = SimpleNamespace(size=lambda dim: (17, 8)[dim])
        calls, layouts = [], []
        def layout(*args):
            layouts.append(args)
            return 'counts', None, 'experts', 'mask'
        def dispatch(*args):
            cores = args[12] or 32
            channels = args[24] if len(args) == 25 else cores
            if cores != channels:
                assert args[22:24] == (None, False)
            prefix = SimpleNamespace(size=lambda dim: (512, channels)[dim])
            calls.append((cores, channels, args[20], args[21]))
            return x,None,None,None,[],object(),prefix,prefix,x,x,'plan','combine'
        policy = resolve_udma_policy(True,512,'udma',None,None,None,None,None)
        buf = SimpleNamespace(_ensure_alive=lambda: None,_communication_stream=None,
            num_device_aiv=64,transport='udma',udma_schedule='peer',num_max_tokens_per_rank=17,
            rank=0,_finish_comm_event=lambda *_, **kw: None,_udma_auto_policy=policy,
            _native=SimpleNamespace(get_dispatch_layout_v2_simt=layout,intranode_dispatch_with_plan=dispatch))
        cfg = v1.Config(8)
        v1.Buffer.get_dispatch_layout(buf,idx,1024,config=cfg)
        v1.Buffer.get_dispatch_layout(buf,idx,1024)
        assert layouts == [(idx,1024,8,None),(idx,1024,32,None)]
        fresh = dict(topk_idx=idx,num_tokens_per_rank='counts',num_tokens_per_expert='experts',is_token_in_rank='mask')
        for requested, expected in ((None,32),(0,8),(16,16),(64,64)):
            h = v1.Buffer.dispatch(buf,x,**fresh,config=cfg,notify_num_sms=requested)[4]
            assert len(h) == 6 and h.num_channels == expected
            assert calls[-1] == (8,expected,None,policy.for_launch(8,8192,'dispatch',v2=False).native_plan())
            for cached in (h,tuple(h)):
                for replay in (None,0,expected):
                    v1.Buffer.dispatch(buf,x,handle=cached,config=v1.Config(32),notify_num_sms=replay)
                    assert calls[-1][:3] == (32,expected,'plan' if cached is h else None)
            assert h.num_channels == expected
        n = len(calls)
        for request in (dict(handle=h,notify_num_sms=8),
                        *(dict(fresh,notify_num_sms=v) for v in (-2,True,4,9,66))):
            try: v1.Buffer.dispatch(buf,x,config=cfg,**request)
            except (ValueError,TypeError): pass
            else: raise AssertionError('invalid Notify configuration accepted')
        buf.num_device_aiv = 48
        try: v1.Buffer.dispatch(buf,x,config=cfg,notify_num_sms=64,**fresh)
        except ValueError: pass
        else: raise AssertionError('excessive Notify cores accepted')
        assert len(calls) == n
        for transport, schedule in (('mte','peer'),('udma','token')):
            buf.transport,buf.udma_schedule=transport,schedule
            try: v1.Buffer.dispatch(buf,x,config=cfg,notify_num_sms=16,**fresh)
            except ValueError as exc: assert 'peer' in str(exc)
            else: raise AssertionError('split Notify accepted for an unsupported transport')
            assert v1.Buffer.dispatch(buf,x,config=cfg,**fresh)[4].num_channels == 8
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
            return recv, recv_scales, None, None, [], None, prefix, prefix, x, None, None, None
        prefix = SimpleNamespace(size=lambda d: (8,32)[d])
        buf = SimpleNamespace(_ensure_alive=lambda: None, _communication_stream=None,
            num_device_aiv=64, transport='udma', udma_schedule='peer',
            num_max_tokens_per_rank=16, rank=0, _finish_comm_event=lambda *_, **kw: None,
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


def test_v1_split_combine_uses_original_private_plan_after_cached_dispatch():
    run_host("""
        from contextlib import nullcontext
        from deep_ep.backends.direct import buffer as v1
        from deep_ep.backends.direct.udma_policy import resolve_udma_policy
        v1._is_capturing = lambda: False
        v1._get_allocation_stream_id = lambda *_: None
        v1._use_comm_stream_after_dependency = lambda *_: nullcontext()
        recorded, events, calls = [], [], []
        v1._record_recv_outputs_on_current_stream = lambda *args: recorded.extend(args)
        x = SimpleNamespace(size=lambda dim: (16, 1536)[dim], element_size=lambda: 2)
        idx = SimpleNamespace(size=lambda dim: (16, 3)[dim], _version=0)
        v1.load_native_module = lambda: SimpleNamespace(dispatch_metadata_output_version=2)
        changed, received = object(), object()
        dispatch_plan, combine_plan, mask = object(), object(), object()
        def dispatch(*args):
            if args[8] is not None:
                assert args[20] is dispatch_plan
            if args[3] is changed:
                assert args[2] is idx and args[6] is layout['num_tokens_per_expert']
                assert args[12] == 8 and args[22:] == (h[5], True, 32)
            plan = combine_plan if args[2] is idx else None
            prefix = SimpleNamespace(size=lambda d: (8,32)[d])
            return x, None, None, received if args[3] is changed else None, [], object(), prefix, prefix, x, x, dispatch_plan, plan
        def finish(_, refs, *, dispatch_consumers=()):
            events.extend(refs)
            recorded.extend(dispatch_consumers)
        def combine(*args):
            calls.append(args)
            return x, args[1]
        buf = SimpleNamespace(_ensure_alive=lambda: None, _communication_stream=None,
            num_max_tokens_per_rank=16, rank=0, transport='udma', _unpack_bias=v1.Buffer._unpack_bias,
            num_device_aiv=64, udma_schedule='peer',
            _finish_comm_event=finish,
            _udma_auto_policy=resolve_udma_policy(True, 8, 'udma', None, None, None, None, None),
            _native=SimpleNamespace(intranode_dispatch_with_plan=dispatch, intranode_combine=combine))
        layout = dict(num_tokens_per_rank=object(), num_tokens_per_expert=object(), is_token_in_rank=mask)
        h = v1.Buffer.dispatch(buf, x, topk_idx=idx, async_finish=True, **layout)[4]
        assert len(h) == 6 and h[4] is mask and h._combine_plan is combine_plan and h._route_topk == 3
        assert all(plan in recorded and plan in events for plan in (dispatch_plan, combine_plan))
        cached = v1.Buffer.dispatch(buf, x, handle=h)
        assert cached[4] is None
        weighted = v1.Buffer.dispatch(buf, x, handle=h, topk_weights=changed, config=v1.Config(8), async_finish=True)
        assert weighted[:5] == (x, None, received, None, None)
        assert received in recorded and all(t in events for t in (received, changed, idx))
        for weights in (None, object()):
            v1.Buffer.combine(buf, cached[0], h, topk_weights=weights)
            assert calls[-1][1] is weights and calls[-1][-3:-1] == (combine_plan, 3)
            assert calls[-1][8] == calls[-1][-1] == 32
        # A mask alone has no proven fan-out bound. Legacy six-tuples have no private plan.
        for legacy in (tuple(h), v1.Buffer.dispatch(buf, x, **layout)[4]):
            v1.Buffer.combine(buf, x, legacy)
            assert calls[-1][-3:-1] == (None, 0)
            try:
                v1.Buffer.dispatch(buf, x, handle=legacy, topk_weights=changed)
            except ValueError as error:
                assert 'original V1 handle' in str(error)
            else:
                raise AssertionError("accepted cached weights without routes")
        idx._version += 1
        try:
            v1.Buffer.dispatch(buf, x, handle=h, topk_weights=changed)
        except ValueError as error:
            assert 'topk_idx changed' in str(error)
        else:
            raise AssertionError("accepted changed routing indices")
        assert len(calls) == 4
        cfg = v1.Config(16)
        for comm, reduce in ((8,32), (32,8), (8,0), (0,4), (0,0)):
            v1.Buffer.combine(buf, x, h, config=cfg, combine_num_sms=comm, reduce_num_sms=reduce)
            assert calls[-1][8] == (comm or 16) and calls[-1][-1] == (reduce or 16)
            assert calls[-1][-3:-1] == (combine_plan, 3)
            assert calls[-1][15] == buf._udma_auto_policy.for_launch(comm or 16,3072,"combine",v2=False).native_plan()
            assert cfg.num_aiv == 16 and h._combine_plan is combine_plan
        for field, invalid in (('combine_num_sms', (True,-1,4,9,66)), ('reduce_num_sms', (False,-1,3,66))):
            for bad in invalid:
                try: v1.Buffer.combine(buf,x,h,config=cfg,**{field:bad})
                except (ValueError, TypeError): pass
                else: raise AssertionError((field,bad))
        buf._udma_auto_policy,buf.transport = None,'mte'
        try: v1.Buffer.combine(buf,x,tuple(h),config=cfg,reduce_num_sms=8)
        except ValueError as exc: assert "UDMA" in str(exc)
        else: raise AssertionError("MTE accepted mismatched core counts")
        assert len(calls) == 9
    """)


@pytest.mark.parametrize("api", ["Buffer", "ElasticBuffer"])
def test_local_abort_is_instance_scoped_and_skips_collectives(api):
    run_host(f"""
        import pytest
        from unittest.mock import Mock
        from deep_ep.backends.direct import api as public, buffer as v1
        from deep_ep.backends.direct.resources import Slot, SlotState
        from deep_ep.utils import kernel_trace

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
        detach = kernel_trace.detach_trace_session = Mock()
        a._kernel_trace = b._kernel_trace = source = object()
        a._trace_session, b._trace_session = sessions = (object(), object())
        first, second = a._native, b._native
        first.fail = 'preflight'
        with pytest.raises(RuntimeError, match='wrong context'):
            a.abort_local()
        assert not a._destroyed and a._native is first
        detach.assert_not_called()
        first.fail = None
        a.abort_local()
        a.abort_local()
        detach.assert_called_once_with(source, sessions[0], synchronized=True)
        assert b._trace_session is sessions[1]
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
        detach.reset_mock()
        with pytest.raises(RuntimeError, match='teardown incomplete'):
            b.abort_local()
        assert b._destroyed and b._native is second
        with pytest.raises(RuntimeError, match='incomplete local abort'):
            b.destroy()
        with pytest.raises(RuntimeError, match='recovered group'):
            b.reinitialize()
        second.fail = None
        b.abort_local()
        detach.assert_called_once_with(source, sessions[1], synchronized=True)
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
            b.num_device_aiv = 64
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
            v2._validate_dispatch_scope = lambda *a: None
            v2._validate_dispatch_tensors = lambda *a: None
            v2._try_record_event = lambda *a: None
            v2._use_stream_after_event = lambda *a: nullcontext()
            v2.load_native_module = lambda: SimpleNamespace(dispatch_host_entry_version=1, v2_simt_layout_version=1)
            options = dict(topk_idx=SimpleNamespace(size=lambda dim: (16, 8)[dim], shape=(16, 8), new_empty=lambda shape: object()),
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
