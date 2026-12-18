# Copyright (c) 2026, Lu Lu

"""Build preflight and artifact checks runnable without SDKs or devices."""

import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import ModuleType, SimpleNamespace
import zipfile

import pytest


@pytest.mark.parametrize("dynamic", [False, True])
def test_shmem_metadata_identity(build, tmp_path, dynamic):
    header = "host_device/shmem_common_macros.h"
    fixed = b"#define ACLSHMEM_DYNAMIC_META 0\n"
    enabled = fixed.replace(b"META 0", b"META 1")
    expected = {
        "revision": "pinned",
        "header_sha256_lf": {header: hashlib.sha256(fixed).hexdigest()},
        "dynamic_header_sha256_lf": {header: hashlib.sha256(enabled).hexdigest()},
    }
    files = {"include/" + header: enabled if dynamic else fixed, "lib/libshmem.so": b"runtime"}
    if dynamic:
        files.update({"lib/libshmem_device.a": b"archive", "src/host_device/shmem_device_symbol.h": b"anchor"})
    for relative, data in files.items():
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    mode = "dynamic" if dynamic else "fixed"
    identity = {
        "revision": "pinned",
        "metadata_mode": mode,
        "sha256": {name: hashlib.sha256(data).hexdigest() for name, data in files.items()},
    }
    manifest = tmp_path / "deepep-sdk.json"
    manifest.write_text(json.dumps(identity))
    assert build.validate_shmem_sdk(tmp_path, expected)["metadata_mode"] == mode
    assert build.shmem_metadata_mode(tmp_path) == mode
    destination = tmp_path / "wheel"
    (destination / ".libs").mkdir(parents=True)
    shutil.copy2(tmp_path / "lib/libshmem.so", destination / ".libs")
    configuration = {
        "SHMEM_ROOT": str(tmp_path),
        "shmem": identity,
        "dispatch_jit_enabled": True,
        "megamoe": {"enabled": False},
    }
    build.bundle_kernel_sources(destination, configuration)
    assert (destination / "_kernel_src/shmem/include" / header).read_bytes() == files["include/" + header]
    assert (destination / ".libs/libshmem_device.a").exists() == dynamic
    (tmp_path / "include" / header).write_bytes(b"changed SDK")
    with pytest.raises(RuntimeError, match="changed during packaging"):
        build.bundle_kernel_sources(destination, configuration)
    (tmp_path / "include" / header).write_bytes(files["include/" + header])
    configuration["dispatch_jit_enabled"] = False
    build.bundle_kernel_sources(destination, configuration)
    assert not (destination / "_kernel_src").exists()
    (destination / ".libs/libshmem.so").write_bytes(b"different runtime")
    with pytest.raises(RuntimeError, match="changed during packaging"):
        build.bundle_kernel_sources(destination, configuration)
    identity["metadata_mode"] = "fixed" if dynamic else "dynamic"
    manifest.write_text(json.dumps(identity))
    with pytest.raises(RuntimeError, match="metadata mode"):
        build.validate_shmem_sdk(tmp_path, expected)
    if dynamic:
        identity["metadata_mode"] = mode
        identity["sha256"].pop("lib/libshmem_device.a")
        manifest.write_text(json.dumps(identity))
        with pytest.raises(RuntimeError, match="device archive"):
            build.validate_shmem_sdk(tmp_path, expected)
        identity["sha256"]["lib/libshmem_device.a"] = hashlib.sha256(b"archive").hexdigest()
        manifest.write_text(json.dumps(identity))
        (tmp_path / "lib/libshmem_device.a").write_bytes(b"replaced")
        with pytest.raises(RuntimeError, match="checksum mismatch"):
            build.validate_shmem_sdk(tmp_path, expected)


@pytest.mark.parametrize(
    "old", ["backends/clos/buffer.py", "backends/pod/elastic.py", "_clos_adapter.py", "_card_adapter.py"]
)
@pytest.mark.parametrize("side", ["build_dir", "install_dir"])
def test_install_rejects_renamed_backend_staging(build, tmp_path, monkeypatch, old, side):
    from setuptools import Distribution

    command = build.CheckedInstallLib(Distribution())
    command.build_dir = str(tmp_path / "build")
    command.install_dir = str(tmp_path / "install")
    obsolete = Path(getattr(command, side)) / "deep_ep" / old
    obsolete.parent.mkdir(parents=True)
    obsolete.write_text("stale implementation")
    monkeypatch.setattr(build.install_lib, "install", lambda _: pytest.fail("must reject before copying files"))
    with pytest.raises(RuntimeError, match="Obsolete backend implementation"):
        command.install()


def native_backends():
    text = (ROOT / "CMakeLists.txt").read_text()
    return json.loads(text.split("set(_capabilities [=[", 1)[1].split("]=])", 1)[0])["machine_backends"]


def test_native_topology_manifest_and_direct_source_paths():
    import re

    entries = native_backends()
    assert set(entries) == {"mesh_clos", "mesh_pcie", "global_clos"}
    assert entries["mesh_clos"]["device_jit"] == {
        "schema": 1,
        "scope": "dispatch",
        "source_root": "jit/kernels/dispatch",
    }
    assert entries["mesh_pcie"]["transport"] == "mte"
    assert entries["global_clos"]["transport"] == "udma"
    assert entries["mesh_pcie"]["module"] == entries["global_clos"]["module"] == "deep_ep._clos_C"
    for backend in ("mesh_pcie", "global_clos"):
        assert entries[backend]["device_jit"] == {"schema": 2, "scope": "dispatch", "source_root": "jit/direct"}
        assert entries[backend]["device_library"] == "libdeepep_clos_kernels.so"
    for name in ("cmake/Direct.cmake", "cmake/device/CMakeLists.txt"):
        cmake = (ROOT / name).read_text()
        assert "csrc/direct" in cmake and "csrc/clos" not in cmake
        for path in re.findall(r'"\$\{_direct(?:_root)?\}/([^"$]+)"', cmake):
            assert (ROOT / "csrc/direct" / path).exists(), path
    assert "deepep_clos_device" in (ROOT / "cmake/Device.cmake").read_text()


ROOT = Path(__file__).resolve().parents[2]
if not (ROOT / "build_support.py").is_file():
    pytest.skip("Build-source tests run before packaging", allow_module_level=True)

CANN_VERSIONS = [
    ("9.2", True),
    ("9.2.0", True),
    ("9.2.0.b080", True),
    ("9.2.1", True),
    ("9.2.1+build1", True),
    ("9.2.1-custom", True),
    ("9.10.0", True),
    ("10.0.0", True),
    ("9.1.99", False),
    ("8.10.0", False),
    ("", False),
    ("9", False),
    ("invalid", False),
    ("9.2RC1", False),
]


def load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def build(monkeypatch):
    module = load(ROOT / "build_support.py")
    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    # Configuration-only tests do not load real framework/device libraries.
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            __version__="test-torch",
            __file__="/fake/torch/__init__.py",
            _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True),
        ),
    )
    monkeypatch.setitem(
        sys.modules, "torch_npu", SimpleNamespace(__version__="test-torch-npu", __file__="/fake/torch_npu/__init__.py")
    )
    return module


def test_platform_and_architecture_rejected(build, monkeypatch):
    with pytest.raises(RuntimeError, match="DEEPEP_NPU_ARCH"):
        build.build_configuration({})
    monkeypatch.setattr(build.platform, "system", lambda: "Windows")
    with pytest.raises(RuntimeError, match="Linux"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950"})


@pytest.mark.parametrize("value", ["on", "yes", "1", ""])
def test_invalid_build_modes_are_rejected(build, value):
    with pytest.raises(RuntimeError, match="MegaMoE"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_BUILD_MEGAMOE": value})
    with pytest.raises(ValueError, match="DEEPEP_DISPATCH_JIT"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_DISPATCH_JIT": value})


def test_missing_sdk_rejected(build):
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950"})


def test_beta_requires_sdk_and_timer_requires_beta(build):
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_BUILD_MEGAMOE": "ON"})
    with pytest.raises(RuntimeError, match="MegaMoE"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_MEGAMOE_TIMER": "ON"})


@pytest.mark.parametrize(
    "fault,version,error",
    [(None, version, None if accepted else r"requires CANN >= 9\.2\.0") for version, accepted in CANN_VERSIONS]
    + [
        ("missing", "9.2.0", "deepep-sdk.json"),
        ("json", "9.2.0", "Expecting value"),
        ("list", "9.2.0", "Invalid SHMEM SDK manifest"),
        ("revision", "9.2.0", "source revision"),
        ("header", "9.2.0", "public API differs"),
        ("checksum", "9.2.0", "checksum mismatch"),
        ("coverage", "9.2.0", "manifest must cover"),
        ("path", "9.2.0", "manifest path"),
        ("missing_library", "9.2.0", "missing"),
        ("missing_device_header", "9.2.0", "missing"),
    ],
)
def test_sdk_identity_and_cann_version(build, monkeypatch, tmp_path, fault, version, error):
    import hashlib
    from types import SimpleNamespace

    cann, sdk = tmp_path / "cann", tmp_path / "shmem"
    files = {
        cann / "include/acl/acl.h": "",
        cann / "compiler/version.info": f"Version={version}",
        cann / "tools/bisheng_compiler/bin/bisheng": "compiler",
        sdk / "include/host/shmem_host_def.h": "host",
        sdk / "include/shmem.h": "public",
        sdk / "src/device/gm2gm/shmemi_device_cc.h": "device",
        sdk / "lib/libshmem.so": "library",
    }
    for path, value in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(value)
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    lock["shmem"]["header_sha256_lf"] = {"host/shmem_host_def.h": hashlib.sha256(b"host").hexdigest()}
    source = tmp_path / "source"
    source.mkdir()
    (source / "dependencies.lock.json").write_text(json.dumps(lock))
    (source / "VERSION").write_text("test")
    header = source / "third-party/deep_jit/include/deep_jit/backend/ascend/backend.hpp"
    header.parent.mkdir(parents=True)
    header.write_text("stub")
    monkeypatch.setattr(build, "ROOT", source)
    monkeypatch.setattr(build, "source_fingerprint", lambda **kwargs: "test")
    monkeypatch.setattr(build, "find_host_compiler", lambda env: (sys.executable, b"test"))
    monkeypatch.setattr(build.shutil, "which", lambda *args, **kwargs: sys.executable)
    monkeypatch.setattr(build.subprocess, "check_output", lambda *args, **kwargs: "cmake version test")
    monkeypatch.setitem(sys.modules, "pybind11", SimpleNamespace(__version__=lock["python_build"]["pybind11"]))
    identity = {
        "revision": lock["shmem"]["revision"],
        "sha256": {
            str(path.relative_to(sdk).as_posix()): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in files
            if path.is_relative_to(sdk) and not path.is_relative_to(sdk / "src")
        },
    }
    if fault == "revision":
        identity["revision"] = "custom"
    elif fault == "header":
        (sdk / "include/host/shmem_host_def.h").write_text("changed header")
    elif fault == "checksum":
        (sdk / "lib/libshmem.so").write_text("changed library")
    elif fault == "coverage":
        del identity["sha256"]["include/host/shmem_host_def.h"]
    elif fault == "path":
        identity["sha256"]["../outside"] = "0" * 64
    manifest = sdk / "deepep-sdk.json"
    if fault != "missing":
        manifest.write_text("invalid json" if fault == "json" else "[]" if fault == "list" else json.dumps(identity))
    if fault == "missing_library":
        (sdk / "lib/libshmem.so").unlink()
    elif fault == "missing_device_header":
        (sdk / "src/device/gm2gm/shmemi_device_cc.h").unlink()
    env = {
        "DEEPEP_NPU_ARCH": "Ascend950",
        "ASCEND_HOME_PATH": str(cann),
        "SHMEM_ROOT": str(sdk),
    }
    if error is not None:
        with pytest.raises((RuntimeError, ValueError), match=error):
            build.build_configuration(env)
        return
    result = build.build_configuration(env)
    assert result["cann"]["version"] == version
    assert result["clos_debug"] is False
    debug = build.build_configuration({**env, "DEEPEP_CLOS_DEBUG": "ON"})
    assert debug["clos_debug"] is True
    assert debug["build_type"] == result["build_type"] == "Release"
    assert build.build_cache_key(debug) != build.build_cache_key(result)
    with pytest.raises(ValueError, match="DEEPEP_CLOS_DEBUG"):
        build.build_configuration({**env, "DEEPEP_CLOS_DEBUG": "invalid"})
    assert (
        result["shmem"]["sha256"]["lib/libshmem.so"]
        == hashlib.sha256((sdk / "lib/libshmem.so").read_bytes()).hexdigest()
    )
    assert result["shmem"]["revision"] == identity["revision"]
    before = build.build_cache_key(result)
    result["shmem"]["sha256"]["lib/libshmem.so"] = "0" * 64
    assert build.build_cache_key(result) != before


@pytest.mark.parametrize("version,accepted", CANN_VERSIONS)
def test_shmem_cann_version(monkeypatch, tmp_path, version, accepted):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    builder = load(ROOT / "scripts/build_shmem.py")
    (tmp_path / "compiler").mkdir()
    (tmp_path / "compiler/version.info").write_text(f"Version={version}\ntimestamp=test\n")
    monkeypatch.setenv("ASCEND_HOME_PATH", str(tmp_path))
    if accepted:
        assert builder.cann_version("9.2.0") == {"Version": version, "timestamp": "test"}
    else:
        with pytest.raises(RuntimeError, match=r"requires CANN >= 9\.2\.0"):
            builder.cann_version("9.2.0")


def test_metadata_no_sdk_or_framework(tmp_path):
    # Query in a copy so egg metadata does not alter the checkout.
    import shutil

    for name in ("setup.py", "build_support.py", "VERSION"):
        shutil.copy2(ROOT / name, tmp_path / name)
    result = subprocess.run(
        [sys.executable, "setup.py", "--name"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ascend-deepep"


def test_sdist_requires_deepjit_only_for_runtime_compilation(build, tmp_path, monkeypatch):
    from setuptools import Distribution

    monkeypatch.setattr(build, "ROOT", tmp_path)
    monkeypatch.setattr(build.sdist, "run", lambda self: "sdist")
    command = build.SourceDistribution(Distribution())
    monkeypatch.setenv("DEEPEP_BUILD_MEGAMOE", "OFF")
    monkeypatch.delenv("DEEPEP_DISPATCH_JIT", raising=False)
    assert command.run() == "sdist"
    monkeypatch.setenv("DEEPEP_DISPATCH_JIT", "ON")
    with pytest.raises(RuntimeError, match="DeepJIT and fmt headers"):
        command.run()
    monkeypatch.setenv("DEEPEP_DISPATCH_JIT", "OFF")
    assert command.run() == "sdist"
    monkeypatch.setenv("DEEPEP_BUILD_MEGAMOE", "ON")
    with pytest.raises(RuntimeError, match="DeepJIT and fmt headers"):
        command.run()


@pytest.mark.parametrize(
    "members,error",
    [
        ({}, "native extension"),
        ({"deep_ep/_C.fake.so": b"test"}, "build identity"),
        (
            {
                "deep_ep/_C.fake.so": b"test",
                "deep_ep/_build_info.json": b"{}",
                "tests/x.py": b"",
            },
            "Unexpected",
        ),
    ],
)
def test_wheel_rejects_missing_or_unexpected_contents(tmp_path, members, error):
    validator = load(ROOT / "scripts/validate_package.py")
    wheel = tmp_path / "test.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, value in members.items():
            archive.writestr(name, value)
    with pytest.raises(RuntimeError, match=error):
        validator.inspect_wheel(wheel)


def test_lock_declares_operators_without_claiming_device_qualification():
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    assert lock["device_kernels"] == [
        "full-notify-metadata",
        "expanded-dispatch-urma-mte",
        "expanded-combine-urma-mte",
        "expanded-dispatch-low-latency",
        "expanded-combine-low-latency",
    ]
    assert len(lock["shmem"]["revision"]) == 40
    assert len(lock["shmem"]["header_sha256_lf"]) == 6
    assert set(lock["shmem"]["dynamic_header_sha256_lf"]) == {"host_device/shmem_common_macros.h"}


@pytest.mark.parametrize("dynamic", [False, True])
def test_pinned_shmem_source_supports_both_metadata_modes(build, tmp_path, dynamic):
    source = ROOT / "third-party/shmem"
    if not (source / ".git").exists():
        pytest.skip("SHMEM submodule not initialized")
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    pinned = lock["shmem"]
    assert pinned["revision"] == revision
    for header in pinned["header_sha256_lf"]:
        data = (source / "include" / header).read_bytes()
        if dynamic and header == "host_device/shmem_common_macros.h":
            # The SDK presets this macro when installing the device-symbol build.
            data = data.replace(b"#define ACLSHMEM_DYNAMIC_META 0", b"#define ACLSHMEM_DYNAMIC_META 1")
        installed = tmp_path / "include" / header
        installed.parent.mkdir(parents=True, exist_ok=True)
        installed.write_bytes(data)
    assert build.validate_shmem_headers(tmp_path, pinned) == ("dynamic" if dynamic else "fixed")


@pytest.mark.parametrize(
    "capability",
    [
        "elastic-notify-metadata-v6",
        "elastic-notify-metadata-v7",
        "elastic-dispatch-expanded-v1",
        "elastic-combine-expanded-v3",
    ],
)
def test_elastic_wheel_requires_device_library(tmp_path, capability, shmem_wheel_payload):
    validator = load(ROOT / "scripts/validate_package.py")
    operations = ["ElasticBuffer.dispatch", "ElasticBuffer.combine"]
    for device_library in (False, True):
        wheel = tmp_path / f"elastic-{device_library}.whl"
        with zipfile.ZipFile(wheel, "w") as archive:
            archive.writestr("deep_ep/_C.fake.so", b"test")
            archive.writestr("deep_ep/deepseek-deepep.LICENSE", b"test")
            archive.writestr(
                "deep_ep/_build_info.json",
                json.dumps(
                    {
                        "communication_operations": operations,
                        "capabilities": [capability],
                        "shmem_runtime": shmem_wheel_payload(archive),
                    }
                ),
            )
            if device_library:
                archive.writestr("deep_ep/libdeepep_kernels.so", b"test")
        if device_library:
            assert validator.inspect_wheel(wheel)["communication_operations"] == operations
        else:
            with pytest.raises(RuntimeError, match="Device library"):
                validator.inspect_wheel(wheel)


@pytest.mark.parametrize(
    "missing", [None, "deep_ep/libdeepep_kernels.so", "deep_ep_experimental/megamoe/libmegamoe_kernel.so"]
)
def test_combined_elastic_megamoe_wheel_requires_both_payloads(tmp_path, missing, shmem_wheel_payload):
    validator = load(ROOT / "scripts/validate_package.py")
    info = {
        "megamoe": {"enabled": True, "timer": True},
        "capabilities": ["elastic-dispatch-expanded-v1", "elastic-combine-expanded-v3"],
        "communication_operations": ["ElasticBuffer.dispatch", "ElasticBuffer.combine"],
    }
    members = {
        "deep_ep/_C.fake.so",
        "deep_ep/libdeepep_kernels.so",
        "deep_ep/deepseek-deepep.LICENSE",
        "deep_ep_experimental/megamoe/__init__.py",
        "deep_ep_experimental/megamoe/api.py",
        "deep_ep_experimental/megamoe/_bf16.py",
        "deep_ep_experimental/megamoe/_autograd.py",
        "deep_ep_experimental/megamoe/benchmark.py",
        "deep_ep_experimental/megamoe/configs/smoke.json",
        "deep_ep_experimental/megamoe/_C.fake.so",
        "deep_ep_experimental/megamoe/libmegamoe_kernel.so",
        "deep_ep_experimental/megamoe/cann.LICENSE",
    }
    wheel = tmp_path / "combined.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        info["shmem_runtime"] = shmem_wheel_payload(archive)
        archive.writestr("deep_ep/_build_info.json", json.dumps(info))
        for name in sorted(members - {missing}):
            archive.writestr(name, b"fixture")
    if missing is None:
        assert validator.inspect_wheel(wheel) == info
    else:
        with pytest.raises(RuntimeError, match="Device library|Incomplete MegaMoE"):
            validator.inspect_wheel(wheel)


def test_cache_survives_source_edits_but_not_toolchain_changes(build):
    configuration = {
        "source_sha256": "before",
        "source_version": "1",
        "build_type": "Release",
        "megamoe": {"enabled": True, "timer": False, "bf16_forward_schedule": "0"},
        "ASCEND_HOME_PATH": "/sdk/cann",
        "SHMEM_ROOT": "/sdk/shmem",
        "arch": "Ascend950",
        "compiler_sha256": "host-1",
        "device_compiler_sha256": "device-1",
        "python_executable": "/python/bin/python",
        "shmem": {"sha256": {"src/header.h": "before"}},
        "build_environment": {"CXXFLAGS": ""},
    }
    key = build.build_cache_key(configuration)
    assert build.build_cache_key({**configuration, "source_sha256": "after", "source_version": "2"}) == key
    for name, value in (
        ("megamoe", {**configuration["megamoe"], "bf16_forward_schedule": "1"}),
        ("build_type", "RelWithDebInfo"),
        ("ASCEND_HOME_PATH", "/sdk/new-cann"),
        ("SHMEM_ROOT", "/sdk/new-shmem"),
        ("compiler_sha256", "host-2"),
        ("device_compiler_sha256", "device-2"),
        ("python_executable", "/new-python/bin/python"),
        ("shmem", {"sha256": {"src/header.h": "after"}}),
        ("build_environment", {"CXXFLAGS": "-g"}),
    ):
        assert build.build_cache_key({**configuration, name: value}) != key


def test_dispatch_dependencies_track_headers_framework_and_abi(build, monkeypatch, tmp_path):
    dependency = tmp_path / "third-party/deep_jit"
    header = dependency / "include/deep_jit/backend/ascend/backend.hpp"
    header.parent.mkdir(parents=True)
    header.write_bytes(b"initial device backend")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    identity, paths = build.framework_configuration()
    assert identity["torch"] == "test-torch" and identity["torch_npu"] == "test-torch-npu"
    assert identity["torch_cxx11_abi"] is True
    assert set(paths) == {"Torch_DIR", "TORCH_NPU_PATH"}
    key = build.build_cache_key({"headers": build.deepjit_headers()})
    header.write_bytes(b"changed device backend")
    assert build.build_cache_key({"headers": build.deepjit_headers()}) != key
    monkeypatch.setattr(sys.modules["torch"]._C, "_GLIBCXX_USE_CXX11_ABI", False)
    different_abi, _ = build.framework_configuration()
    assert different_abi["torch_cxx11_abi"] is False
    assert build.build_cache_key({"direct": different_abi}) != build.build_cache_key({"direct": identity})


def test_dispatch_adapter_edits_reuse_cmake_build_directory(build, monkeypatch, tmp_path):
    dependency = tmp_path / "third-party/deep_jit/include/deep_jit/backend/ascend/backend.hpp"
    dependency.parent.mkdir(parents=True)
    dependency.write_bytes(b"unchanged dependency")
    adapter = tmp_path / "csrc/runtime/dispatch_jit/cache.hpp"
    adapter.parent.mkdir(parents=True)
    adapter.write_bytes(b"first")
    monkeypatch.setattr(build, "ROOT", tmp_path)
    original = build.deepjit_headers()
    adapter.write_bytes(b"second")
    updated = build.deepjit_headers()
    assert build.build_cache_key({"dispatch_jit": original}) == build.build_cache_key({"dispatch_jit": updated})


def test_dispatch_build_requires_framework_and_vendored_sources(build, monkeypatch, tmp_path):
    monkeypatch.setattr(build, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="initialize the third-party/deep_jit submodule"):
        build.deepjit_headers()
    monkeypatch.setitem(sys.modules, "torch_npu", None)
    with pytest.raises(RuntimeError, match="require torch and torch_npu"):
        build.framework_configuration()


@pytest.fixture
def source_native(build, monkeypatch, tmp_path):
    source = tmp_path / "checkout"
    package = source / "deep_ep"
    package.mkdir(parents=True)
    probe = package / "probe"
    try:
        probe.symlink_to("target")
    except OSError:
        pytest.skip("Source builds require symlink support")
    probe.unlink()
    monkeypatch.setattr(build, "ROOT", source)
    monkeypatch.setattr(build.sysconfig, "get_config_var", lambda key: ".test.so")
    destination = tmp_path / "temporary-staging"
    destination.mkdir()
    names = [
        "_C.test.so",
        "_clos_C.test.so",
        "libdeepep_kernels.so",
        "libdeepep_clos_kernels.so",
        "libdeepep_instances.so",
        "_build_info.json",
    ]
    for name in names:
        (destination / name).write_bytes(("first:" + name).encode())
    (destination / ".libs").mkdir()
    (destination / "_kernel_src/shmem/include").mkdir(parents=True)
    (destination / "_kernel_src/shmem/include/shmem.h").write_bytes(b"SDK header")
    for name in build.SHMEM_RUNTIME_LIBRARIES:
        (destination / ".libs" / name).write_bytes(b"SDK")
    (source / "cmake").mkdir()
    shutil.copyfile(ROOT / "cmake/DispatchJitSources.txt", source / "cmake/DispatchJitSources.txt")
    for name in build.jit_source_paths():
        path = destination / "jit" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(("first:" + name.as_posix()).encode())
    return package, destination, names


def test_source_native_snapshot_survives_staging_removal_and_refresh(build, source_native):
    package, destination, names = source_native
    build.publish_source_native(destination)
    first = (package / ".native-build").resolve()
    for name in names:
        assert (package / name).is_symlink()
        assert (package / name).read_bytes() == (destination / name).read_bytes()
        (destination / name).write_bytes(b"second")
    assert (package / "jit").is_symlink()
    jit_files = [path.relative_to(destination) for path in (destination / "jit").rglob("*") if path.is_file()]
    for name in jit_files:
        assert (package / name).read_bytes() == (destination / name).read_bytes()
        (destination / name).write_bytes(b"second JIT")
    # The first complete build is not changed by staging a second one.
    assert (package / names[0]).read_bytes().startswith(b"first:")
    assert all((package / name).read_bytes().startswith(b"first:") for name in jit_files)
    build.publish_source_native(destination)
    assert (package / ".native-build").resolve() != first
    build.shutil.rmtree(destination)
    assert all((first / name).read_bytes().startswith(b"first:") for name in names)
    assert all((package / name).read_bytes() == b"second" for name in names)
    assert (package / ".libs").is_symlink()
    assert all((package / ".libs" / name).read_bytes() == b"SDK" for name in build.SHMEM_RUNTIME_LIBRARIES)
    assert (package / "_kernel_src/shmem/include/shmem.h").read_bytes() == b"SDK header"
    assert all((package / name).read_bytes() == b"second JIT" for name in jit_files)


@pytest.mark.parametrize(
    "missing",
    [
        "_clos_C.test.so",
        "libdeepep_clos_kernels.so",
        "_kernel_src/shmem/include/shmem.h",
        "jit/kernels/dispatch/dispatch_impl.hpp",
        "jit/kernels/dispatch/low_latency.cpp",
        "jit/kernels/dispatch/tiling.hpp",
        "jit/DeepJIT.LICENSE",
        "jit/direct/common/types.h",
        "jit/direct/common/launch.h",
        "jit/direct/common/kernel_trace_layout.h",
        "jit/direct/kernels/common/kernel_trace.h",
        "jit/direct/kernels/common/udma_shared_sender.h",
        "jit/direct/kernels/dispatch/dispatch.cpp",
        "jit/direct/kernels/dispatch/dispatch_udma.cpp",
        "jit/direct/kernels/dispatch/udma_dispatch_sender.h",
    ],
)
def test_incomplete_payload_keeps_previous_source_build(build, source_native, missing):
    package, destination, _ = source_native
    build.publish_source_native(destination)
    first = (package / ".native-build").readlink()
    previous = (package / missing).read_bytes()
    (destination / missing).unlink()
    with pytest.raises(RuntimeError, match="Incomplete native build"):
        build.publish_source_native(destination)
    assert (package / ".native-build").readlink() == first
    assert (package / missing).read_bytes() == previous


@pytest.mark.parametrize("fault", [None, "missing", "unexpected", "retired", "edited"])
def test_jit_source_manifest_covers_transitive_direct_sources(build, source_native, fault):
    import hashlib

    _, destination, _ = source_native
    dependency = destination / "jit/direct/kernels/dispatch/udma_dispatch_sender.h"
    if fault == "missing":
        dependency.unlink()
    elif fault == "unexpected":
        (destination / "jit/direct/obsolete.cpp").write_bytes(b"stale source")
    elif fault in {"retired", "edited"}:
        obsolete = destination / "jit/kernels/dispatch/jit_spec.hpp"
        obsolete.write_bytes(b"old" if fault == "retired" else b"locally edited")
        (destination / "_build_info.json").write_text(
            json.dumps({"jit_sources": {"kernels/dispatch/jit_spec.hpp": hashlib.sha256(b"old").hexdigest()}})
        )
    if fault in {"missing", "unexpected", "edited"}:
        with pytest.raises(RuntimeError, match="Incomplete or stale Device JIT payload"):
            build.packaged_jit_sources(destination)
    else:
        manifest = build.packaged_jit_sources(destination)
        if fault == "retired":
            assert not obsolete.exists()
        assert (
            manifest["direct/kernels/dispatch/udma_dispatch_sender.h"]
            == hashlib.sha256(dependency.read_bytes()).hexdigest()
        )
        assert set(manifest) == {name.as_posix() for name in build.jit_source_paths()}


@pytest.mark.parametrize("megamoe", [False, True])
def test_switch_to_aot_retires_only_managed_jit_sources(build, source_native, megamoe):
    package, destination, _ = source_native
    build.publish_source_native(destination)
    sources = build.packaged_jit_sources(destination)
    (destination / "_build_info.json").write_text(json.dumps({"jit_sources": sources}))
    foreign = destination / "jit/foreign.hpp"
    foreign.write_bytes(b"unmanaged")
    with pytest.raises(RuntimeError, match="stale Device JIT"):
        build.packaged_jit_sources(destination, enabled=False)
    assert foreign.read_bytes() == b"unmanaged"
    foreign.unlink()
    assert build.packaged_jit_sources(destination, enabled=False) == {}
    assert not (destination / "jit").exists()
    if not megamoe:
        shutil.rmtree(destination / "_kernel_src")
    build.publish_source_native(destination, dispatch_jit=False, megamoe=megamoe)
    assert not (package / "jit").is_symlink()
    assert (package / "_kernel_src").is_symlink() is megamoe
    assert (package / "libdeepep_clos_kernels.so").is_file()


@pytest.mark.parametrize("side", ["build_dir", "install_dir"])
@pytest.mark.parametrize("stale", ["_build_info.json", "jit/old.h", "_kernel_src/old.h", ".libs/libshmem_device.a"])
def test_aot_skip_build_rejects_stale_jit_staging(build, monkeypatch, tmp_path, side, stale):
    from setuptools import Distribution

    monkeypatch.setenv("DEEPEP_DISPATCH_JIT", "OFF")
    monkeypatch.setenv("DEEPEP_BUILD_MEGAMOE", "OFF")
    command = build.CheckedInstallLib(Distribution())
    command.build_dir = str(tmp_path / "build")
    command.install_dir = str(tmp_path / "install")
    path = Path(getattr(command, side)) / "deep_ep" / stale
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"dispatch_jit_enabled": True}))
    with pytest.raises(RuntimeError, match="Stale .*JIT staging"):
        command.install()
    assert path.is_file()


@pytest.mark.parametrize("side", ["build_dir", "install_dir"])
def test_skip_build_install_preserves_direct_aot_library(build, monkeypatch, tmp_path, side):
    from setuptools import Distribution

    command = build.CheckedInstallLib(Distribution())
    command.build_dir = str(tmp_path / "build")
    command.install_dir = str(tmp_path / "install")
    required = Path(getattr(command, side)) / "deep_ep/libdeepep_clos_kernels.so"
    required.parent.mkdir(parents=True)
    required.write_bytes(b"non-Dispatch AOT library")
    calls = []
    monkeypatch.setattr(build.install_lib, "install", lambda self: calls.append(self) or [str(required)])
    assert command.install() == [str(required)]
    assert calls == [command]
    assert required.read_bytes() == b"non-Dispatch AOT library"


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "missing",
        "corrupt",
        "manifest",
        "unexpected",
        "missing_library",
        "missing_library_metadata",
        "missing_host",
        "schema",
        "scope",
        "non_dispatch_source",
        "missing_ll_entry",
        "missing_udma_schedule_header",
        "missing_trace_header",
        "missing_kernel_trace_header",
        "missing_kernel_trace_layout",
        "dynamic",
        "missing_archive",
        "sdk_header",
    ],
)
def test_direct_jit_wheel_requires_complete_source_closure(build, tmp_path, shmem_wheel_payload, fault):
    validator = load(ROOT / "scripts/validate_package.py")
    sources = {name.as_posix(): name.as_posix().encode() for name in build.jit_source_paths()}
    manifest = {name: hashlib.sha256(data).hexdigest() for name, data in sources.items()}
    dependency = "direct/kernels/dispatch/udma_dispatch_sender.h"
    assert dependency in sources
    if fault == "missing":
        sources.pop(dependency)
    elif fault == "corrupt":
        sources[dependency] = b"changed dependency"
    elif fault == "unexpected":
        sources["direct/stale.cpp"] = b"stale source"
    elif fault == "non_dispatch_source":
        name = "direct/kernels/combine/combine.cpp"
        sources[name] = b"unwanted non-Dispatch JIT source"
        manifest[name] = hashlib.sha256(sources[name]).hexdigest()
    backends = native_backends()
    if fault in ("schema", "scope"):
        backends["global_clos"]["device_jit"][fault] = 1 if fault == "schema" else "device"
    if fault == "missing_library_metadata":
        backends["mesh_pcie"].pop("device_library")
    info = dict(
        communication_operations=[],
        dispatch_jit_enabled=True,
        dispatch_jit={"mesh_dispatch_abi": 4},
        jit_sources={} if fault == "manifest" else manifest,
        machine_backends=backends,
    )
    missing = {
        "missing_ll_entry": "kernels/dispatch/low_latency.cpp",
        "missing_udma_schedule_header": "direct/kernels/dispatch/udma_dispatch_schedule.h",
        "missing_trace_header": "direct/kernels/dispatch/dispatch_device_trace.h",
        "missing_kernel_trace_header": "direct/kernels/common/kernel_trace.h",
        "missing_kernel_trace_layout": "direct/common/kernel_trace_layout.h",
    }.get(fault)
    if missing:
        sources.pop(missing)
        manifest.pop(missing)
    wheel = tmp_path / "direct-jit.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("deep_ep/_C.fake.so", b"Host fixture")
        archive.writestr("deep_ep/libdeepep_kernels.so", b"Mesh AOT library")
        if fault != "missing_host":
            archive.writestr("deep_ep/_clos_C.fake.so", b"Direct Host fixture")
        if fault != "missing_library":
            archive.writestr("deep_ep/libdeepep_clos_kernels.so", b"non-Dispatch AOT library")
        archive.writestr("licenses/deepseek-deepep.LICENSE", b"license")
        info["shmem_runtime"] = shmem_wheel_payload(archive)
        dynamic = fault in ("dynamic", "missing_archive")
        hashes = {"lib/libshmem.so": info["shmem_runtime"]["libshmem.so"]}
        info["shmem"] = {"metadata_mode": "dynamic" if dynamic else "fixed", "sha256": hashes}
        for name in ("include/shmem.h", "src/device/gm2gm/shmemi_device_cc.h"):
            hashes[name] = hashlib.sha256(b"header").hexdigest()
            archive.writestr("deep_ep/_kernel_src/shmem/" + name, b"corrupt" if fault == "sdk_header" else b"header")
        if dynamic:
            hashes["lib/libshmem_device.a"] = hashlib.sha256(b"device").hexdigest()
            if fault != "missing_archive":
                archive.writestr("deep_ep/.libs/libshmem_device.a", b"device")
        archive.writestr("deep_ep/_build_info.json", json.dumps(info))
        for name, data in sources.items():
            archive.writestr("deep_ep/jit/" + name, data)
    if fault not in (None, "dynamic"):
        with pytest.raises(RuntimeError, match="JIT|Direct.*(?:extension|library)"):
            validator.inspect_wheel(wheel)
    else:
        assert validator.inspect_wheel(wheel) == info


@pytest.mark.parametrize("fault", [None, "mesh", "direct", "metadata", "mode", "jit", "sdk", "archive"])
def test_aot_wheel_excludes_dispatch_jit(tmp_path, shmem_wheel_payload, fault):
    validator = load(ROOT / "scripts/validate_package.py")
    backends = native_backends()
    for entry in backends.values():
        entry.pop("device_jit")
    info = dict(communication_operations=[], dispatch_jit_enabled=False, machine_backends=backends)
    if fault == "metadata":
        info["jit_sources"] = {}
    if fault == "mode":
        info["dispatch_jit_enabled"] = True
    wheel = tmp_path / "aot.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("deep_ep/_C.fake.so", b"Mesh Host")
        archive.writestr("deep_ep/_clos_C.fake.so", b"Direct Host")
        archive.writestr("licenses/deepseek-deepep.LICENSE", b"license")
        if fault != "mesh":
            archive.writestr("deep_ep/libdeepep_kernels.so", b"Mesh AOT")
        if fault != "direct":
            archive.writestr("deep_ep/libdeepep_clos_kernels.so", b"Direct AOT")
        stale = {
            "jit": "jit/DeepJIT.LICENSE",
            "sdk": "_kernel_src/shmem/include/shmem.h",
            "archive": ".libs/libshmem_device.a",
        }
        if fault in stale:
            archive.writestr("deep_ep/" + stale[fault], b"stale")
        info["shmem_runtime"] = shmem_wheel_payload(archive)
        archive.writestr("deep_ep/_build_info.json", json.dumps(info))
    if fault:
        with pytest.raises(RuntimeError, match="JIT|Device library"):
            validator.inspect_wheel(wheel)
    else:
        assert validator.inspect_wheel(wheel) == info


def test_jit_manifest_matches_device_includes(build):
    import re

    csrc = ROOT / "csrc"
    expected = {Path("DeepJIT.LICENSE")}
    for root, entries in (
        (csrc, ("kernels/launch.hpp", "kernels/dispatch/dispatch_impl.hpp", "kernels/dispatch/low_latency.cpp")),
        (csrc / "direct", ("kernels/dispatch/dispatch.cpp", "kernels/dispatch/dispatch_udma.cpp")),
    ):
        pending = [root / entry for entry in entries]
        while pending:
            path = pending.pop().resolve()
            name = path.relative_to(csrc)
            if name in expected:
                continue
            expected.add(name)
            for header in re.findall(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', path.read_text(encoding="utf-8"), re.M):
                for candidate in (path.parent / header, root / header):
                    if candidate.is_file():
                        pending.append(candidate)
                        break
    assert build.jit_source_paths() == expected


def test_direct_jit_source_closure_excludes_other_operators(build):
    names = {path.as_posix() for path in build.jit_source_paths() if path.parts[0] == "direct"}
    assert {name for name in names if name.endswith(".cpp")} == {
        "direct/kernels/dispatch/dispatch.cpp",
        "direct/kernels/dispatch/dispatch_udma.cpp",
    }
    assert {
        "direct/common/types.h",
        "direct/common/launch.h",
        "direct/kernels/common/udma_shared_sender.h",
        "direct/kernels/dispatch/udma_dispatch_sender.h",
    }.issubset(names)
    assert all(
        name.startswith(("direct/common/", "direct/kernels/common/", "direct/kernels/dispatch/")) for name in names
    )


@pytest.mark.parametrize("missing", [None, "libshmem_utils.so", "aclshmem_bootstrap_uid.so"])
def test_bundle_shmem_runtime(build, tmp_path, missing):
    sdk = tmp_path / "sdk"
    (sdk / "lib").mkdir(parents=True)
    destination = tmp_path / "package"
    destination.mkdir()
    for name in build.SHMEM_RUNTIME_LIBRARIES:
        if name != missing:
            (sdk / "lib" / name).write_bytes(name.encode())
    if missing:
        with pytest.raises(RuntimeError, match="Incomplete SHMEM runtime"):
            build.bundle_shmem_runtime(sdk, destination)
        assert not (destination / ".libs").exists()
    else:
        hashes = build.bundle_shmem_runtime(sdk, destination)
        build.shutil.rmtree(sdk)
        assert set(hashes) == set(build.SHMEM_RUNTIME_LIBRARIES)
        for name, digest in hashes.items():
            path = destination / ".libs" / name
            assert not path.is_symlink()
            assert build.hashlib.sha256(path.read_bytes()).hexdigest() == digest


@pytest.mark.parametrize("fault", [None, "missing", "checksum", "manifest", "license", "extra"])
def test_wheel_shmem_runtime_integrity(tmp_path, shmem_wheel_payload, fault):
    validator = load(ROOT / "scripts/validate_package.py")
    wheel = tmp_path / "bundle.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        hashes = shmem_wheel_payload(archive)
        archive.writestr("deep_ep/_C.fake.so", "fixture")
        archive.writestr("licenses/deepseek-deepep.LICENSE", "fixture")
        if fault == "manifest":
            hashes.pop("libshmem.so")
        archive.writestr(
            "deep_ep/_build_info.json", json.dumps({"communication_operations": [], "shmem_runtime": hashes})
        )
    with zipfile.ZipFile(wheel) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    target = "deep_ep/.libs/libshmem_utils.so"
    if fault == "missing":
        members.pop(target)
    elif fault == "checksum":
        members[target] = b"wrong SDK"
    elif fault == "license":
        members.pop("licenses/cann.LICENSE")
    elif fault == "extra":
        members["deep_ep/.libs/old.so"] = b"old SDK"
    with zipfile.ZipFile(wheel, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    if fault:
        with pytest.raises(RuntimeError, match="SHMEM"):
            validator.inspect_wheel(wheel)
    else:
        assert validator.inspect_wheel(wheel)["shmem_runtime"] == hashes


def test_incomplete_source_native_build_keeps_previous_links(build, source_native):
    package, destination, names = source_native
    build.publish_source_native(destination)
    first = (package / ".native-build").readlink()
    (destination / names[0]).write_bytes(b"new")
    (destination / names[1]).unlink()
    with pytest.raises(RuntimeError, match="Incomplete native build"):
        build.publish_source_native(destination)
    assert (package / ".native-build").readlink() == first
    assert (package / names[0]).read_bytes().startswith(b"first:")


@pytest.mark.parametrize("foreign_link", [False, True])
def test_source_native_never_overwrites_unmanaged_files(build, source_native, foreign_link):
    package, destination, names = source_native
    path = package / names[0]
    if foreign_link:
        path.symlink_to(destination / names[0])
    else:
        path.write_bytes(b"user file")
    with pytest.raises(RuntimeError, match="unmanaged source artifact"):
        build.publish_source_native(destination)
    assert path.is_symlink() == foreign_link
    assert not (package / ".native-build").exists()


def test_source_native_removes_only_managed_old_abi_links(build, source_native, monkeypatch):
    package, destination, names = source_native
    build.publish_source_native(destination)
    for name in names[:2]:
        (destination / name).rename(destination / name.replace(".test.so", ".next.so"))
    monkeypatch.setattr(build.sysconfig, "get_config_var", lambda key: ".next.so")
    build.publish_source_native(destination)
    assert all(not (package / name).is_symlink() for name in names[:2])
    assert (package / "_C.next.so").is_file()


def test_source_native_recovers_after_build_directory_removed(build, source_native):
    package, destination, names = source_native
    build.publish_source_native(destination)
    build.shutil.rmtree(build.ROOT / "build")
    assert (package / names[0]).is_symlink() and not (package / names[0]).exists()
    build.publish_source_native(destination)
    assert all((package / name).is_file() for name in names)


@pytest.mark.parametrize("jit", [True, False])
@pytest.mark.parametrize(
    "beta,timer,inplace,schedule,clos_debug",
    [
        (False, False, False, "0", False),
        (True, False, False, "0", True),
        (True, True, False, "1", False),
        (False, False, True, "0", True),
    ],
)
def test_packaging_uses_cmake_capabilities_and_removes_old_library(
    build, monkeypatch, tmp_path, beta, timer, inplace, schedule, clos_debug, jit
):
    from setuptools import Distribution, Extension

    # This CPU-only test mocks the build tools, including their discovery paths.
    pybind11_cmake_dir = str(tmp_path / "pybind11 cmake")
    pybind11 = ModuleType("pybind11")
    pybind11.get_cmake_dir = lambda: pybind11_cmake_dir
    monkeypatch.setitem(sys.modules, "pybind11", pybind11)

    catlass = tmp_path / "catlass"
    shmem = tmp_path / "shmem"
    jit_headers = {
        catlass / "include/catlass/catlass.hpp": "CATLASS header",
        catlass / "examples/common/catlass_helper.hpp": "CATLASS helper",
        shmem / "include/shmem.h": "SHMEM header",
    }
    for path, contents in jit_headers.items():
        if beta or path.is_relative_to(shmem):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(contents, encoding="utf-8")
    configuration = {
        "megamoe": {"enabled": beta, "timer": timer, "bf16_forward_schedule": schedule},
        "clos_debug": clos_debug,
        "CATLASS_ROOT": str(catlass) if beta else "",
        "source_sha256": "current",
        "source_version": "1",
        "cmake_path": "/tools/cmake",
        "compiler_path": "/tools/c++",
        "ASCEND_HOME_PATH": "/sdk/cann",
        "SHMEM_ROOT": str(shmem),
        "shmem": {"sha256": {"include/shmem.h": hashlib.sha256(b"SHMEM header").hexdigest()}},
        "build_type": "RelWithDebInfo",
        "python_executable": "/private/python",
        "build_environment": {"CXXFLAGS": "-I/private/include"},
        "dispatch_jit_enabled": jit,
        "direct": {"torch_cxx11_abi": False},
        "framework_paths": {"Torch_DIR": "/private/torch/cmake", "TORCH_NPU_PATH": "/private/torch_npu"},
    }
    if jit:
        configuration["dispatch_jit"] = {"headers": {"runtime.hpp": "sha256"}, "torch_cxx11_abi": False}
    monkeypatch.setattr(build, "build_configuration", lambda: configuration)
    # CMakeBuild.run checks these flags before calling build_configuration().
    monkeypatch.setenv("DEEPEP_BUILD_MEGAMOE", "ON" if beta else "OFF")
    monkeypatch.setenv("DEEPEP_BUILD_EP_GMM_FUSED", "OFF")
    monkeypatch.setenv("CMAKE_BUILD_PARALLEL_LEVEL", "6")
    ext = Extension("deep_ep._C", sources=[])
    command = build.CMakeBuild(Distribution({"ext_modules": [ext]}))
    command.ensure_finalized()
    command.build_temp = str(tmp_path / "temp")
    command.build_lib = str(tmp_path / "lib")
    destination = Path(command.get_ext_fullpath(ext.name)).parent
    destination.mkdir(parents=True)
    (destination / "libdeepep_notify.so").write_bytes(b"old")
    (destination / "libdeepep_clos_kernels.so").write_bytes(b"old Direct AOT")
    obsolete_modules = [
        f"_{op}{suffix}" for op in ("notify", "dispatch", "combine") for suffix in (".py", "_layout.py")
    ]
    for name in obsolete_modules:
        (destination / name).write_text("old module\n")
    calls = []
    capabilities = {"capabilities": ["test-built-target"], "communication_operations": []}

    def run(argv):
        calls.append(list(map(str, argv)))
        if "-B" in argv:
            directory = Path(argv[argv.index("-B") + 1])
            (directory / "compiler-info.json").write_text('{"id":"test","version":"1"}')
            (directory / "capabilities.json").write_text(json.dumps(capabilities))
        if "--install" in argv:
            (destination / "libdeepep_kernels.so").write_bytes(b"new")
            (destination / "libdeepep_clos_kernels.so").write_bytes(b"new non-Dispatch AOT")
            for name in build.jit_source_paths() if jit else ():
                path = destination / "jit" / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(b"installed JIT source")

    monkeypatch.setattr(build, "checked_run", run)
    monkeypatch.setattr(build, "bundle_shmem_runtime", lambda sdk, target: {"test": "hash"})
    published = []
    monkeypatch.setattr(build, "publish_source_native", lambda path, **kwargs: published.append((path, kwargs)))
    command.inplace = inplace

    def setuptools_run(self):
        # setuptools hides inplace while building into its staging directory.
        self.inplace = False
        self.build_extension(ext)

    monkeypatch.setattr(build.build_ext, "run", setuptools_run)
    command.run()
    assert published == ([] if inplace else [(destination.resolve(), {"dispatch_jit": jit, "megamoe": beta})])
    assert "-DCMAKE_BUILD_TYPE=RelWithDebInfo" in calls[0]
    assert "-DDEEPEP_DEVICE_JOBS=6" in calls[0]
    assert f"-DDEEPEP_CLOS_DEBUG={'ON' if clos_debug else 'OFF'}" in calls[0]
    assert "-DTorch_DIR=/private/torch/cmake" in calls[0]
    assert "-DTORCH_NPU_PATH=/private/torch_npu" in calls[0]
    assert "-DDEEPEP_TORCH_CXX11_ABI=0" in calls[0]
    assert f"-DDEEPEP_DISPATCH_JIT={'ON' if jit else 'OFF'}" in calls[0]
    assert f"-DDEEPEP_BUILD_MEGAMOE={'ON' if beta else 'OFF'}" in calls[0]
    assert f"-DDEEPEP_MEGAMOE_TIMER={'ON' if timer else 'OFF'}" in calls[0]
    assert f"-DDEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE={schedule}" in calls[0]
    assert f"-Dpybind11_DIR={pybind11_cmake_dir}" in calls[0]
    assert calls[1][-2:] == ["--parallel", "6"]
    kernel_src = destination / "_kernel_src"
    if beta:
        assert len(calls) == 4
        assert Path(calls[3][1]).name == "prepare_jit_headers.py"
        assert (kernel_src / "megamoe/catlass/include/catlass/catlass.hpp").read_text() == "CATLASS header"
        assert (kernel_src / "megamoe/catlass/examples/common/catlass_helper.hpp").read_text() == "CATLASS helper"
    else:
        assert len(calls) == 3
        assert not (kernel_src / "megamoe").exists()
    if beta or jit:
        assert (kernel_src / "shmem/include/shmem.h").read_text() == "SHMEM header"
    else:
        assert not kernel_src.exists()
    assert not (destination / "libdeepep_notify.so").exists()
    assert (destination / "libdeepep_clos_kernels.so").read_bytes() == b"new non-Dispatch AOT"
    assert all(not (destination / name).exists() for name in obsolete_modules)
    info = json.loads((destination / "_build_info.json").read_text())
    assert info["capabilities"] == capabilities["capabilities"]
    assert info["source_sha256"] == "current"
    assert info["megamoe"] == configuration["megamoe"]
    assert info["clos_debug"] is clos_debug
    assert info["dispatch_jit_enabled"] is jit
    if jit:
        assert info["dispatch_jit"] == configuration["dispatch_jit"]
        assert set(info["jit_sources"]) == {name.as_posix() for name in build.jit_source_paths()}
    else:
        assert not (destination / "jit").exists()
        assert not {"dispatch_jit", "jit_sources"}.intersection(info)
    assert "framework_paths" not in info
    assert "CATLASS_ROOT" not in info
    assert not {"cmake_path", "compiler_path", "python_executable", "build_environment"}.intersection(info)


def test_compiler_symlink_keeps_invocation_name(build, monkeypatch, tmp_path):
    from types import SimpleNamespace

    cann, sdk = tmp_path / "cann", tmp_path / "sdk"
    files = {
        cann / "include/acl/acl.h": "",
        cann / "compiler/version.info": "Version=9.2.0",
        cann / "tools/bisheng_compiler/bin/bisheng": "device compiler",
        sdk / "include/host/shmem_host_def.h": "host declarations",
        sdk / "include/shmem.h": "public declarations",
        sdk / "src/device/gm2gm/shmemi_device_cc.h": "device declarations",
        sdk / "lib/libshmem.so": "installed library",
    }
    for path, data in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(data)
    # Keep SDK validation enabled with a matching synthetic lock and manifest.
    import hashlib

    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    lock["shmem"]["header_sha256_lf"] = {
        "host/shmem_host_def.h": hashlib.sha256(files[sdk / "include/host/shmem_host_def.h"].encode()).hexdigest()
    }
    source = tmp_path / "source"
    source.mkdir()
    (source / "dependencies.lock.json").write_text(json.dumps(lock))
    (source / "VERSION").write_text((ROOT / "VERSION").read_text())
    header = source / "third-party/deep_jit/include/deep_jit/backend/ascend/backend.hpp"
    header.parent.mkdir(parents=True)
    header.write_text("stub")
    monkeypatch.setattr(build, "ROOT", source)
    manifest = {
        "revision": lock["shmem"]["revision"],
        "sha256": {
            str(path.relative_to(sdk)): hashlib.sha256(data.encode()).hexdigest()
            for path, data in files.items()
            if path.is_relative_to(sdk)
        },
    }
    (sdk / "deepep-sdk.json").write_text(json.dumps(manifest))
    tools = tmp_path / "bin"
    tools.mkdir()
    wrapper = tools / "ccache"
    wrapper.write_text('#!/bin/sh\ncase "$0" in */c++) echo "C++ compiler";; *) exit 1;; esac\n')
    wrapper.chmod(0o755)
    compiler = tools / "c++"
    compiler.symlink_to(wrapper)
    cmake = tools / "cmake"
    cmake.write_text('#!/bin/sh\necho "cmake version test"\n')
    cmake.chmod(0o755)
    lock = json.loads((ROOT / "dependencies.lock.json").read_text())
    monkeypatch.setitem(sys.modules, "pybind11", SimpleNamespace(__version__=lock["python_build"]["pybind11"]))
    monkeypatch.setattr(build, "source_fingerprint", lambda **kwargs: "test sources")
    config = build.build_configuration(
        {
            "DEEPEP_NPU_ARCH": "Ascend950",
            "ASCEND_HOME_PATH": str(cann),
            "SHMEM_ROOT": str(sdk),
            "PATH": str(tools),
        }
    )
    assert config["compiler_path"] == str(compiler)
    # The exact path passed to CMake must still dispatch as a C++ compiler.
    assert subprocess.check_output([config["compiler_path"], "--version"], text=True).strip() == "C++ compiler"


@pytest.mark.parametrize(
    "available,expected",
    [
        (["c++", "g++", "clang++"], "c++"),
        (["g++", "clang++"], "g++"),
        (["clang++"], "clang++"),
        (["bisheng++", "bisheng"], "bisheng++"),
        (["bisheng"], "bisheng"),
    ],
)
def test_auto_host_compiler_order(build, tmp_path, available, expected):
    for name in available:
        path = tmp_path / name
        path.write_text('#!/bin/sh\necho "test C++ compiler"\n')
        path.chmod(0o755)
    compiler, _ = build.find_host_compiler({"PATH": str(tmp_path)})
    assert compiler == str(tmp_path / expected)


def test_host_compiler_fallback_and_explicit_override(build, tmp_path):
    broken, good = tmp_path / "c++", tmp_path / "clang++"
    broken.write_text("#!/bin/sh\nexit 1\n")
    good.write_text('#!/bin/sh\necho "test clang"\n')
    broken.chmod(0o755)
    good.chmod(0o755)
    env = {"PATH": str(tmp_path)}
    assert build.find_host_compiler(env)[0] == str(good)
    with pytest.raises(RuntimeError, match="Explicit CXX"):
        build.find_host_compiler({**env, "CXX": str(broken)})
    assert build.find_host_compiler({**env, "CXX": str(good)})[0] == str(good)
    cache = tmp_path / "ccache"
    cache.write_text('#!/bin/sh\necho "ccache version"\n')
    cache.chmod(0o755)
    with pytest.raises(RuntimeError, match="standalone cache launcher"):
        build.find_host_compiler({**env, "CXX": str(cache)})


def test_host_compiler_cann_path_and_missing(build, tmp_path):
    env = {"PATH": str(tmp_path), "ASCEND_HOME_PATH": str(tmp_path / "cann")}
    with pytest.raises(RuntimeError, match="No runnable Host C[+][+] compiler"):
        build.find_host_compiler(env)
    compiler = tmp_path / "cann/tools/bisheng_compiler/bin/bisheng"
    compiler.parent.mkdir(parents=True)
    compiler.write_text('#!/bin/sh\necho "bisheng"\n')
    compiler.chmod(0o755)
    assert build.find_host_compiler(env)[0] == str(compiler)
