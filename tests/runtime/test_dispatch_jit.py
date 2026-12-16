"""SDK-free configuration, Mesh HT cache identity and validation-tool checks.

These checks do not establish Ascend ABI, ELF loading or multi-rank correctness.
"""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from deep_ep import _jit as jit

ROOT = Path(__file__).resolve().parents[2]


def test_missing_dependencies_fail_before_native_compile(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="missing"):
        jit.content_signature([tmp_path / "missing"])
    for name in ("ASCEND_HOME_PATH", "ASCEND_TOOLKIT_HOME", "SHMEM_ROOT"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(RuntimeError, match="requires"):
        jit.initialize(Mock(dispatch_jit_abi=4), tmp_path)


@pytest.mark.parametrize("layout", ["x86_64-linux", "aarch64-linux", "neutral"])
def test_jit_finds_same_sdk_adv_api_layout(jit_package, layout):
    library, _, cann, native, _ = jit_package
    adv = cann / ("asc/include/adv_api" if layout == "neutral" else f"{layout}/asc/include/adv_api")
    adv.mkdir(parents=True)
    (adv / "device.h").write_text("// adv_api\n")
    module = Mock(dispatch_jit_abi=4, shmem_dynamic_meta=False, shmem_library_path=native.shmem_library_path)
    jit.initialize(module, library)
    module.init_dispatch_jit.assert_called_once()
    first_signature = module.init_dispatch_jit.call_args.args[-1]
    (adv / "device.h").write_text("// updated adv_api\n")
    jit._initialize.cache_clear()
    jit.initialize(module, library)
    assert module.init_dispatch_jit.call_args.args[-1] != first_signature


def test_mesh_dispatch_sets_session_instance_in_generated_entry_and_simt_publisher():
    # Both execution domains select their instance independently. Hard-coding
    # zero can pass single-buffer tests while addressing the wrong SHMEM heap.
    ops = (ROOT / "csrc/ops/dispatch.cpp").read_text(encoding="utf-8")
    assert ops.index("t.instance_id = session.instance_id()") < ops.index("auto config = t;")
    kernels = ROOT / "csrc/kernels/dispatch"
    entry = (kernels / "jit_spec.hpp").read_text(encoding="utf-8").split("void dispatch_jit_kernel(", 1)[1]
    assert entry.index("aclshmemx_instance_ctx_set(runtime.instance_id)") < entry.index("Dispatch<true>")
    peer = (kernels / "peer_address.hpp").read_text(encoding="utf-8")
    assert "asc_vf_call<PublishPeerAddressRecordVf>(dim3(128), book, outgoing, t.rank, t.world, t.instance_id)" in peer
    assert peer.index("simt::aclshmemx_instance_ctx_set(instance_id)") < peer.index("simt::aclshmem_putmem(")


def test_mesh_shared_module_thunk_matches_native_launch_arguments():
    # DeepJIT supplies addresses of the host argument values. The six device
    # pointers must be dereferenced once; the trailing tiling is passed by value.
    kernels = ROOT / "csrc/kernels/dispatch"
    native = (kernels / "jit_launcher.hpp").read_text(encoding="utf-8")
    assert "workspace, destinations, forward, counts, weights, scales, tiling);" in native
    spec = (kernels / "jit_spec.hpp").read_text(encoding="utf-8")
    thunk = spec.rsplit("#ifdef DEEPEP_JIT_SHARED_MODULE", 1)[1].split("#endif", 1)[0]
    assert 'DEEPEP_EXPORT const char* deepep_jit_entry_name() { return "dispatch_jit_kernel"; }' in thunk
    signature = "void deepep_jit_launch_dispatch_jit_kernel(uint32_t blocks, void* stream, void* const* args)"
    assert "DEEPEP_EXPORT " + signature in thunk
    launch = thunk.split("dispatch_jit_kernel<<<blocks, DEEPEP_KERNEL_LAUNCH_UB(192 * 1024), stream>>>(", 1)[1]
    pointers = [f"*static_cast<uint8_t* const*>(args[{i}])" for i in range(6)]
    arguments = [*pointers, "*static_cast<const ascend_deepep::DispatchTiling*>(args[6])"]
    assert launch.split(");", 1)[0].split() == ", ".join(arguments).split()


@pytest.mark.parametrize("mode", ["on_demand_generic", "preloaded_generic"])
def test_validator_requires_one_mesh_program_per_context(mode):
    from scripts.jit.validate_dispatch import validate_cache_record

    record = dict(cache_mode=mode, key="mesh", context_kernel_count=1)
    validate_cache_record(record)
    validate_cache_record(record, record.copy())
    with pytest.raises(AssertionError, match="different artifact"):
        validate_cache_record({**record, "key": "late"}, record)
    with pytest.raises(AssertionError, match="one Mesh HT program"):
        validate_cache_record({**record, "context_kernel_count": 2})
    with pytest.raises(AssertionError, match="cache mode"):
        validate_cache_record({**record, "cache_mode": "unknown"})


@pytest.mark.parametrize("world", [True, 0, 1, 3, 1024])
def test_prepare_rejects_unsupported_world_before_sdk_discovery(world):
    with pytest.raises(ValueError, match="power of two"):
        jit.prepare(object(), world)


def test_prepare_only_passes_world_to_native(monkeypatch):
    prepare = Mock()
    module = SimpleNamespace(dispatch_jit_abi=4, prepare_dispatch_jit=prepare)
    monkeypatch.setattr(jit, "initialize", lambda native, root: None)
    assert jit.prepare(module, 128) is prepare.return_value
    prepare.assert_called_once_with(128)


@pytest.mark.parametrize("path", ["ht", "ll", "dynamic"])
def test_prepare_rejects_an_old_installed_extension(monkeypatch, path):
    monkeypatch.setattr(
        jit, "_configuration", lambda native, root: pytest.fail("old extension must fail before SDK discovery")
    )
    native = Mock(dispatch_jit_abi=3, shmem_dynamic_meta=path == "dynamic")
    with pytest.raises(RuntimeError, match="rebuild the package"):
        if path == "ht":
            jit.prepare(native, 128)
        else:
            jit.preload_mesh(native, low_latency=path == "ll")
    native.preload_mesh_dispatch_jit.assert_not_called()
    native.prepare_mesh_ll_dispatch_jit.assert_not_called()


@pytest.mark.parametrize("message", ["requires at least 64 AIVs", "Bisheng compilation failed"])
def test_prepare_propagates_native_capacity_or_compile_failure(monkeypatch, message):
    def fail(world):
        raise RuntimeError(message)

    module = SimpleNamespace(dispatch_jit_abi=4, prepare_dispatch_jit=fail)
    monkeypatch.setattr(jit, "initialize", lambda native, root: None)
    with pytest.raises(RuntimeError, match=message):
        jit.prepare(module, 2)


@pytest.mark.parametrize("machine_type", ["mesh_clos", "global_clos", "mesh_pcie"])
def test_validator_qualifies_only_the_selected_jit_backend(monkeypatch, machine_type):
    from deep_ep import _machine
    from scripts.jit.validate_dispatch import select_jit_backend

    group, observed = object(), []
    selection = dict(machine_type=machine_type, source="rootinfo")

    def select(**kwargs):
        observed.append(kwargs)
        return selection

    monkeypatch.setattr(_machine, "select", select)
    if machine_type == "mesh_clos":
        assert select_jit_backend(group) is selection
    else:
        with pytest.raises(NotImplementedError, match=f"selected {machine_type} uses Direct kernels"):
            select_jit_backend(group)
    assert observed == [dict(group=group)]


def test_validator_runs_the_requested_cases_and_preserves_runtime_options(tmp_path):
    from scripts.jit.validate_dispatch import load_cases

    path = tmp_path / "cases.json"
    path.write_text(json.dumps([dict(hidden=4096), dict(topk=4, weights=False, profile=True)]))
    args = SimpleNamespace(
        cases=path,
        ep_size=2,
        tokens=33,
        hidden=7168,
        topk=6,
        experts=1024,
        dtype="bf16",
        weights=True,
        profile=False,
        route="random",
        seed=1,
        routing="cached",
        dedup_mode="auto",
    )
    cases = load_cases(args)
    assert len(cases) == 2 and cases[0]["hidden"] == 4096
    assert cases[1]["topk"] == 4 and cases[1]["weights"] is False
    assert cases[1]["profile"] is True
    path.write_text('[{"hidden": 4112, "dtype": "fp8"}]')
    with pytest.raises(ValueError, match="aligned"):
        load_cases(args)


def test_validator_propagates_peer_failure():
    from scripts.jit.validate_dispatch import check_all_ranks

    class Group:
        def all_gather_object(self, output, value):
            output[:] = [value, "peer failed"]

    with pytest.raises(AssertionError, match="peer failed"):
        check_all_ranks(Group(), 2, lambda: None)


def test_validator_preserves_latest_rank_and_server_plans():
    from scripts.jit.validate_dispatch import rank_dedup_enabled

    for world in (8, 16):
        assert rank_dedup_enabled(world, "auto") is True
        assert rank_dedup_enabled(world, "rank") is True
        assert rank_dedup_enabled(world, "server") is False
    assert rank_dedup_enabled(128, "auto") is False
    with pytest.raises(ValueError, match="EP8/16"):
        rank_dedup_enabled(32, "rank")
    with pytest.raises(ValueError, match="auto, rank or server"):
        rank_dedup_enabled(8, "invalid")
