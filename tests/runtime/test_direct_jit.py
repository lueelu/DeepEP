"""CPU-only source identity and preparation for Direct Dispatch JIT."""

import hashlib
from types import ModuleType

import pytest


@pytest.fixture
def jit():
    from deep_ep.backends.direct import _jit

    return _jit


@pytest.fixture
def environment(jit_package, monkeypatch, jit):
    from deep_ep import _jit as shared, _native

    root, _, cann, core, _ = jit_package
    (cann / "asc/include/adv_api").mkdir(parents=True)
    header = root / "jit/direct/common/types.h"
    header.write_text("// native tiling identity\n")
    native = ModuleType("fake_direct_native")
    native.direct_jit_abi = 6
    native.direct_jit_types_sha256 = hashlib.sha256(header.read_bytes()).hexdigest()
    native.initializations, native.preparations = [], []
    native.init_direct_jit = lambda *args: native.initializations.append(args)
    native.prepare_direct_jit = native.preparations.append
    monkeypatch.setattr(_native, "require_native", lambda _: core)
    monkeypatch.setattr(jit, "_library_root", lambda: root)
    return root, native, shared, core


def test_direct_preparation_initializes_once_but_checks_each_context(jit, environment):
    root, native, _, _ = environment
    for transport in ("mte", "mte", "udma"):
        jit.prepare(native, transport)
    assert len(native.initializations) == 1
    assert native.preparations == ["mte", "mte", "udma"]
    assert native.initializations[0][0] == str(root)
    includes = native.initializations[0][1]
    assert str(root / "jit/direct") in includes
    assert str(root / "jit") not in includes


@pytest.mark.parametrize("transport", ["auto", "mte", "roce", "sdma"])
def test_existing_direct_aliases_keep_mte_kernel_family(jit, environment, transport):
    _, native, _, _ = environment
    jit.prepare(native, transport)
    assert native.preparations == ["mte"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("direct_jit_abi", 5),
        ("direct_jit_types_sha256", "missing"),
        ("prepare_direct_jit", None),
    ],
)
def test_old_native_is_rejected_before_compile(jit, environment, field, value):
    _, native, _, _ = environment
    setattr(native, field, value)
    with pytest.raises(ImportError):
        jit.prepare(native, "mte")
    assert not native.initializations and not native.preparations


@pytest.mark.parametrize("core_dynamic", [False, True])
def test_mixed_shmem_metadata_modes_fail_before_compile(jit, environment, core_dynamic):
    _, native, _, core = environment
    core.shmem_dynamic_meta = core_dynamic
    native.shmem_dynamic_meta = not core_dynamic
    with pytest.raises(RuntimeError, match="different SHMEM metadata modes"):
        jit.prepare(native, "udma")
    assert not native.initializations and not native.preparations


@pytest.mark.parametrize("missing", [False, True])
def test_native_source_abi_mismatch_fails_before_compile(jit, environment, missing):
    root, native, _, _ = environment
    header = root / "jit/direct/common/types.h"
    if missing:
        header.unlink()
    else:
        header.write_text("// wrong snapshot\n")
    with pytest.raises(RuntimeError, match="tiling header"):
        jit.prepare(native, "udma")
    assert not native.initializations and not native.preparations


def test_direct_signature_rejects_replaced_bundled_shmem(jit, environment):
    root, native, _, _ = environment
    (root / ".libs/libshmem.so").write_bytes(b"another loaded SHMEM")
    with pytest.raises(RuntimeError, match="libshmem.so"):
        jit.initialize(native, root)


def test_failed_initialization_is_retryable(jit, environment):
    _, native, _, _ = environment
    original = native.init_direct_jit

    def fail(*args):
        raise RuntimeError("temporary configure error")

    native.init_direct_jit = fail
    with pytest.raises(RuntimeError, match="temporary"):
        jit.prepare(native, "mte")
    native.init_direct_jit = original
    jit.prepare(native, "mte")
    assert len(native.initializations) == 1
