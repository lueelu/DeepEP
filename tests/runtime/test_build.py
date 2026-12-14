# Copyright (c) 2026, Lu Lu

"""Build preflight and artifact checks runnable without SDKs or devices."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import ModuleType
import zipfile

import pytest


@pytest.mark.parametrize("dynamic", [False, True])
def test_shmem_metadata_identity(build, tmp_path, dynamic):
    import hashlib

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


def test_native_topology_manifest_and_direct_source_paths():
    import re

    text = (ROOT / "CMakeLists.txt").read_text()
    manifest = json.loads(text.split("CONTENT [=[", 1)[1].split("]=])", 1)[0])
    entries = manifest["machine_backends"]
    assert set(entries) == {"mesh_clos", "mesh_pcie", "global_clos"}
    assert entries["mesh_pcie"]["transport"] == "mte"
    assert entries["global_clos"]["transport"] == "udma"
    assert entries["mesh_pcie"]["module"] == entries["global_clos"]["module"] == "deep_ep._clos_C"
    for name in ("cmake/Direct.cmake", "cmake/device/CMakeLists.txt"):
        cmake = (ROOT / name).read_text()
        assert "csrc/direct" in cmake and "csrc/clos" not in cmake
        for path in re.findall(r'"\$\{_direct(?:_root)?\}/([^"$]+)"', cmake):
            assert (ROOT / "csrc/direct" / path).exists(), path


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
    from types import SimpleNamespace

    monkeypatch.setitem(
        sys.modules, "torch", SimpleNamespace(__version__="build-test", _C=SimpleNamespace(_GLIBCXX_USE_CXX11_ABI=True))
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(__version__="build-test"))
    return module


def test_platform_and_architecture_rejected(build, monkeypatch):
    with pytest.raises(RuntimeError, match="DEEPEP_NPU_ARCH"):
        build.build_configuration({})
    monkeypatch.setattr(build.platform, "system", lambda: "Windows")
    with pytest.raises(RuntimeError, match="Linux"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950"})


@pytest.mark.parametrize("value", ["on", "yes", "1", ""])
def test_beta_never_silently_enabled(build, value):
    with pytest.raises(RuntimeError, match="MegaMoE"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_BUILD_MEGAMOE": value})


def test_missing_sdk_rejected(build):
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950"})


def test_beta_requires_sdk_and_timer_requires_beta(build):
    with pytest.raises(RuntimeError, match="ASCEND_HOME_PATH"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_BUILD_MEGAMOE": "ON"})
    with pytest.raises(RuntimeError, match="MegaMoE"):
        build.build_configuration({"DEEPEP_NPU_ARCH": "Ascend950", "DEEPEP_MEGAMOE_TIMER": "ON"})


@pytest.mark.parametrize(
    "fault,version,accepted",
    [(None, version, accepted) for version, accepted in CANN_VERSIONS]
    + [
        (fault, "9.2.0", True)
        for fault in (
            "missing",
            "json",
            "list",
            "revision",
            "header",
            "checksum",
            "coverage",
            "path",
            "missing_library",
            "missing_device_header",
        )
    ],
)
def test_sdk_identity_and_cann_version(build, monkeypatch, tmp_path, fault, version, accepted):
    import hashlib
    import warnings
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
    monkeypatch.setattr(build, "ROOT", source)
    monkeypatch.setattr(build, "source_fingerprint", lambda: "test")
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
        identity["sha256"] = {}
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
    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        if fault in ("missing_library", "missing_device_header"):
            with pytest.raises(RuntimeError, match="missing"):
                build.build_configuration(env)
            return
        if not accepted:
            with pytest.raises(RuntimeError, match=r"requires CANN >= 9\.2\.0"):
                build.build_configuration(env)
            return
        result = build.build_configuration(env)
    assert result["cann"]["version"] == version
    assert result["clos_debug"] is False
    if fault is None:
        debug = build.build_configuration({**env, "DEEPEP_CLOS_DEBUG": "ON"})
        assert debug["clos_debug"] is True
        assert debug["build_type"] == result["build_type"] == "Release"
        assert build.build_cache_key(debug) != build.build_cache_key(result)
        with pytest.raises(ValueError, match="DEEPEP_CLOS_DEBUG"):
            build.build_configuration({**env, "DEEPEP_CLOS_DEBUG": "invalid"})
    assert bool(messages) == (fault is not None)
    assert all("continuing with SHMEM_ROOT=" in str(message.message) for message in messages)
    assert (
        result["shmem"]["sha256"]["lib/libshmem.so"]
        == hashlib.sha256((sdk / "lib/libshmem.so").read_bytes()).hexdigest()
    )
    assert result["shmem"]["revision"] == ("unknown" if fault in ("missing", "json", "list") else identity["revision"])
    assert manifest.exists() == (fault != "missing")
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
    pinned = build.shmem_lock_for_revision(lock, revision)
    assert pinned == lock["shmem"]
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
        "shmem_device_headers": {"header.h": "before"},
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
        ("shmem_device_headers", {"header.h": "after"}),
        ("build_environment", {"CXXFLAGS": "-g"}),
    ):
        assert build.build_cache_key({**configuration, name: value}) != key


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
    for name in build.SHMEM_RUNTIME_LIBRARIES:
        (destination / ".libs" / name).write_bytes(b"SDK")
    return package, destination, names


def test_source_native_snapshot_survives_staging_removal_and_refresh(build, source_native):
    package, destination, names = source_native
    build.publish_source_native(destination)
    first = (package / ".native-build").resolve()
    for name in names:
        assert (package / name).is_symlink()
        assert (package / name).read_bytes() == (destination / name).read_bytes()
        (destination / name).write_bytes(b"second")
    # The first complete build is not changed by staging a second one.
    assert (package / names[0]).read_bytes().startswith(b"first:")
    build.publish_source_native(destination)
    assert (package / ".native-build").resolve() != first
    build.shutil.rmtree(destination)
    assert all((package / name).read_bytes() == b"second" for name in names)
    assert (package / ".libs").is_symlink()
    assert all((package / ".libs" / name).read_bytes() == b"SDK" for name in build.SHMEM_RUNTIME_LIBRARIES)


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
    build, monkeypatch, tmp_path, beta, timer, inplace, schedule, clos_debug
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
    if beta:
        for path, contents in jit_headers.items():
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
        "build_type": "RelWithDebInfo",
        "python_executable": "/private/python",
        "build_environment": {"CXXFLAGS": "-I/private/include"},
    }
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

    monkeypatch.setattr(build, "checked_run", run)
    monkeypatch.setattr(build, "bundle_shmem_runtime", lambda sdk, target: {"test": "hash"})
    published = []
    monkeypatch.setattr(build, "publish_source_native", published.append)
    command.inplace = inplace

    def setuptools_run(self):
        # setuptools hides inplace while building into its staging directory.
        self.inplace = False
        self.build_extension(ext)

    monkeypatch.setattr(build.build_ext, "run", setuptools_run)
    command.run()
    assert published == ([] if inplace else [destination.resolve()])
    assert "-DCMAKE_BUILD_TYPE=RelWithDebInfo" in calls[0]
    assert "-DDEEPEP_DEVICE_JOBS=6" in calls[0]
    assert f"-DDEEPEP_CLOS_DEBUG={'ON' if clos_debug else 'OFF'}" in calls[0]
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
        assert (kernel_src / "shmem/include/shmem.h").read_text() == "SHMEM header"
    else:
        assert len(calls) == 3
        assert not kernel_src.exists()
    assert not (destination / "libdeepep_notify.so").exists()
    assert all(not (destination / name).exists() for name in obsolete_modules)
    info = json.loads((destination / "_build_info.json").read_text())
    assert info["capabilities"] == capabilities["capabilities"]
    assert info["source_sha256"] == "current"
    assert info["megamoe"] == configuration["megamoe"]
    assert info["clos_debug"] is clos_debug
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
    monkeypatch.setattr(build, "source_fingerprint", lambda: "test sources")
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
