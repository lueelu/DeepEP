"""An isolated Dispatch wheel tree with no external SHMEM installation."""

import hashlib
import json
from types import SimpleNamespace

import pytest


@pytest.fixture
def jit_package(monkeypatch, tmp_path):
    from deep_ep import _jit

    cann, root = tmp_path / "cann", tmp_path / "package"
    sdk = root / "_kernel_src/shmem"
    monkeypatch.setenv("ASCEND_HOME_PATH", str(cann))
    monkeypatch.delenv("SHMEM_ROOT", raising=False)
    monkeypatch.setattr(_jit.platform, "machine", lambda: "x86_64")
    for path in (
        cann / "include",
        cann / "x86_64-linux/include",
        cann / "compiler/tikcpp",
        sdk / "include/host_device",
        sdk / "src/host_device",
        sdk / "src/device_simt",
        root / "jit/kernels",
        root / "jit/direct/common",
        root / ".libs",
    ):
        path.mkdir(parents=True)
    library = root / ".libs/libshmem.so"
    library.write_bytes(b"host")
    (sdk / "src/device_simt/shmem_device_simt_instance.h").write_bytes(b"SIMT")
    native = SimpleNamespace(shmem_dynamic_meta=False, shmem_library_path=lambda: str(library))

    def record():
        files = {p.relative_to(sdk).as_posix(): p for p in sdk.rglob("*") if p.is_file()}
        files.update({"lib/" + p.name: p for p in library.parent.iterdir()})
        hashes = {name: hashlib.sha256(p.read_bytes()).hexdigest() for name, p in files.items()}
        identity = dict(metadata_mode="dynamic" if native.shmem_dynamic_meta else "fixed", sha256=hashes)
        (root / "_build_info.json").write_text(json.dumps({"shmem": identity}))

    record()
    return root, sdk, cann, native, record
