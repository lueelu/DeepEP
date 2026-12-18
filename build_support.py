# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""One native configure/build/install path; no network or device side effects."""

import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from setuptools.command.build_ext import build_ext
from setuptools.command.build import build
from setuptools.command.egg_info import egg_info
from setuptools.command.install_lib import install_lib
from setuptools.command.sdist import sdist

ROOT = Path(__file__).resolve().parent

# Runtime closure of the pinned SDK; CANN and driver libraries remain external.
SHMEM_RUNTIME_LIBRARIES = (
    "libshmem_utils.so",
    "aclshmem_bootstrap_config_store.so",
    "aclshmem_bootstrap_uid.so",
    "libshmem.so",
)


def bundle_shmem_runtime(sdk, destination):
    """Copy SDK runtime files, following SDK links into a self-contained wheel."""
    sources = [Path(sdk) / "lib" / name for name in SHMEM_RUNTIME_LIBRARIES]
    for path in sources:
        if not path.is_file():
            raise RuntimeError(f"Incomplete SHMEM runtime: missing {path}")
    directory = destination / ".libs"
    if directory.is_symlink():
        raise RuntimeError(f"Refusing to replace linked SHMEM staging: {directory}")
    # This directory belongs to build staging; discard stale SDK payloads.
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir()
    hashes = {}
    for source in sources:
        target = directory / source.name
        shutil.copy2(source, target)
        hashes[source.name] = hashlib.sha256(target.read_bytes()).hexdigest()
    return hashes


class BuildEggInfo(egg_info):
    def finalize_options(self):
        # Source metadata must not shadow the installed distribution in pip.
        # Preserve an explicit --egg-base from the PEP 517 metadata hook.
        if self.egg_base is None:
            self.egg_base = "build/metadata"
            Path(self.egg_base).mkdir(parents=True, exist_ok=True)
        super().finalize_options()


def enabled(name, environment=None):
    env = os.environ if environment is None else environment
    value = env.get(name, "OFF").upper()
    if value not in {"ON", "OFF", "1", "0", "TRUE", "FALSE"}:
        raise ValueError(f"{name} must be ON or OFF, got {value!r}")
    return value in {"ON", "1", "TRUE"}


def dispatch_jit_enabled(environment=None):
    env = os.environ if environment is None else environment
    mode = env.get("DEEPEP_DISPATCH_JIT", "OFF")
    if mode not in {"ON", "OFF"}:
        raise ValueError(f"DEEPEP_DISPATCH_JIT must be ON or OFF, got {mode!r}")
    return mode == "ON"


class ConfiguredBuild(build):
    def finalize_options(self):
        default_lib = (
            self.build_lib is None
            and (self.build_platlib if self.distribution.has_ext_modules() else self.build_purelib) is None
        )
        default_temp = self.build_temp is None
        super().finalize_options()
        # Switching back to a cached CMake build must not reuse newer binaries
        # staged by the other Dispatch implementation.
        variants = []
        if not dispatch_jit_enabled():
            variants.append("dispatch-aot")
        if enabled("DEEPEP_BUILD_EP_GMM_FUSED"):
            variants.append("ep-gmm-fused-shared")
            if enabled("DEEPEP_LINEINFO"):
                variants.append("lineinfo")
        if not variants:
            return
        variant = "-".join(variants)
        if default_lib:
            self.build_lib = str(Path(self.build_lib).with_name(Path(self.build_lib).name + "-" + variant))
        if default_temp:
            self.build_temp = str(Path(self.build_temp).with_name(Path(self.build_temp).name + "-" + variant))


class CheckedInstallLib(install_lib):
    def install(self):
        # install_lib recursively copies staging, including stale native files
        # that build_py does not know about. Check even with bdist_wheel --skip-build.
        component_enabled = enabled("DEEPEP_BUILD_EP_GMM_FUSED")
        dispatch_jit = dispatch_jit_enabled()
        for directory in (self.build_dir, self.install_dir):
            root = Path(directory)
            package = root / "deep_ep"
            metadata = package / "_build_info.json"
            if metadata.is_file():
                info = json.loads(metadata.read_text(encoding="utf-8"))
                if info.get("dispatch_jit_enabled", "jit_sources" in info) is not dispatch_jit:
                    raise RuntimeError(f"Stale DEEPEP_DISPATCH_JIT staging at {package}; rebuild before installing")
            if not dispatch_jit:
                stale = ["jit"]
                if os.environ.get("DEEPEP_BUILD_MEGAMOE", "OFF") != "ON":
                    stale += ["_kernel_src", ".libs/libshmem_device.a"]
                for name in stale:
                    if (package / name).exists():
                        raise RuntimeError(
                            f"Stale JIT staging at {package / name}; use a clean build/install directory"
                        )
            # Renamed internal implementations must not survive in a reused
            # wheel staging directory alongside the canonical topology packages.
            for old in ("backends/clos", "backends/pod", "_clos_adapter.py", "_card_adapter.py"):
                obsolete = root / "deep_ep" / old
                files = obsolete.rglob("*") if obsolete.is_dir() else (obsolete,)
                if any(path.is_file() and "__pycache__" not in path.parts for path in files):
                    raise RuntimeError(
                        f"Obsolete backend implementation at {obsolete}. "
                        "Use a clean build/install directory for the topology package layout."
                    )
            compatibility = root / "ascend_deepep"
            # Only ship the forwarding files from this source tree, never an
            # old implementation or its native libraries left in build staging.
            for path in compatibility.rglob("*"):
                if not path.is_file() or "__pycache__" in path.parts:
                    continue
                source = ROOT / "ascend_deepep" / path.relative_to(compatibility)
                if not source.is_file() or path.read_bytes() != source.read_bytes():
                    raise RuntimeError(
                        f"Obsolete ascend_deepep package file at {path}. "
                        "Use a clean build/install directory; only the current compatibility aliases are supported."
                    )
            for component in root.glob("**/deep_ep_experimental/ep_gmm_fused"):
                relative = component.relative_to(root).as_posix()
                if not component_enabled or relative != "deep_ep_experimental/ep_gmm_fused":
                    raise RuntimeError(
                        f"Stale EP_GMM_FUSED staging at {component}. "
                        f"Move {root} outside the build tree and rebuild; "
                        "use separate --build-lib paths for different component configurations."
                    )
        return super().install()


class SourceDistribution(sdist):
    def run(self):
        if not dispatch_jit_enabled() and os.environ.get("DEEPEP_BUILD_MEGAMOE") != "ON":
            return super().run()
        for dependency, header in (("deep_jit", "deep_jit/backend/ascend/backend.hpp"), ("fmt", "fmt/format.h")):
            if not (ROOT / "third-party" / dependency / "include" / header).is_file():
                raise RuntimeError(
                    "Creating a source distribution requires the locked DeepJIT and fmt headers. "
                    "Run git submodule update --init third-party/deep_jit third-party/fmt"
                )
        super().run()


def source_fingerprint(*, deepjit):
    files = [
        ROOT / name
        for name in (
            "VERSION",
            "setup.py",
            "pyproject.toml",
            "build_support.py",
            "CMakeLists.txt",
            "cmake/DispatchJitSources.txt",
            "dependencies.lock.json",
            "MANIFEST.in",
            "requirements-dev.txt",
            "requirements-build.txt",
            ".gitmodules",
            "experiments/ep_gmm_fused/tests/requirements.txt",
            "third-party/deepseek-deepep.LICENSE",
            "third-party/cann.LICENSE",
            "third-party/deepseek-deepjit.LICENSE",
        )
    ]
    for name in (
        "deep_ep",
        "csrc",
        "cmake",
        "scripts",
        "tests",
        "benchmarks",
        "experiments/megamoe",
        "experiments/ep_gmm_fused",
        *(("third-party/deep_jit/include", "third-party/fmt/include") if deepjit else ()),
    ):
        files.extend(
            path
            for path in (ROOT / name).rglob("*")
            if (path.suffix in {".sh", ".py", ".cpp", ".hpp", ".h", ".cmake", ".json"} or path.name == "CMakeLists.txt")
            and path.name != "_build_info.json"
            and not path.is_relative_to(ROOT / "deep_ep/jit")
            and not path.is_relative_to(ROOT / "deep_ep/_kernel_src")
        )
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def checked_run(argv, **kwargs):
    subprocess.run([str(arg) for arg in argv], check=True, timeout=1800, **kwargs)


def shmem_metadata_mode(root):
    header = Path(root) / "include/host_device/shmem_common_macros.h"
    if not header.is_file():
        return "fixed"
    definitions = re.findall(r"^\s*#define\s+ACLSHMEM_DYNAMIC_META\s+([^\r\n]+)", header.read_text(), re.M)
    if not definitions:
        return "fixed"
    if len(definitions) != 1 or definitions[0].strip() not in ("0", "1"):
        raise RuntimeError("Invalid SHMEM metadata mode in installed header")
    return "dynamic" if definitions[0].strip() == "1" else "fixed"


def shmem_sdk_inputs(root):
    root = Path(root)
    files = {path for sub in ("include", "src") for path in (root / sub).rglob("*") if path.suffix in {".h", ".hpp"}}
    files.add(root / "lib/libshmem.so")
    if shmem_metadata_mode(root) == "dynamic":
        files.update((root / "lib/libshmem_device.a", root / "src/host_device/shmem_device_symbol.h"))
    return sorted(files)


def validate_shmem_headers(root, expected):
    mode = shmem_metadata_mode(root)
    headers = dict(expected["header_sha256_lf"])
    if mode == "dynamic":
        overrides = expected.get("dynamic_header_sha256_lf")
        if not overrides:
            raise RuntimeError("Pinned SHMEM SDK does not support dynamic metadata")
        headers.update(overrides)
    for relative, digest in headers.items():
        data = (Path(root) / "include" / relative).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError(f"SHMEM public API differs from the pinned SDK: {relative}")
    return mode


def validate_shmem_sdk(root, expected):
    manifest = Path(root) / "deepep-sdk.json"
    if not manifest.is_file():
        raise RuntimeError("SHMEM SDK needs deepep-sdk.json; see scripts/record_shmem_sdk.py")
    sdk = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(sdk, dict) or not isinstance(sdk.get("sha256"), dict):
        raise ValueError("Invalid SHMEM SDK manifest")
    if sdk.get("revision") != expected["revision"]:
        raise RuntimeError("SHMEM SDK source revision differs from dependencies.lock.json")
    mode = validate_shmem_headers(root, expected)
    if sdk.get("metadata_mode", "fixed") != mode:
        raise RuntimeError("SHMEM metadata mode differs from SDK identity")
    if mode == "dynamic":
        required = {path.relative_to(Path(root)).as_posix() for path in shmem_sdk_inputs(root)}
        if not required.issubset(sdk.get("sha256", {})):
            raise RuntimeError("Dynamic SHMEM SDK manifest must cover device archive and headers")
    for relative, digest in sdk["sha256"].items():
        path = (manifest.parent / relative).resolve()
        if not path.is_relative_to(manifest.parent.resolve()) or not path.is_file():
            raise RuntimeError("Invalid SHMEM SDK manifest path")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"SHMEM SDK checksum mismatch: {relative}")
    required = {"lib/libshmem.so", *("include/" + name for name in expected["header_sha256_lf"])}
    if not required.issubset(sdk["sha256"]):
        raise RuntimeError("SHMEM SDK manifest must cover the locked headers and libshmem.so")
    return sdk


def build_cache_key(configuration):
    """Keep object files across source edits; isolate incompatible toolchains."""
    identity = {key: value for key, value in configuration.items() if key not in {"source_sha256", "source_version"}}
    identity["source_root"] = str(ROOT.resolve())
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]


def find_host_compiler(env):
    """Select an executable without resolving compiler-wrapper symlinks."""
    explicit = env.get("CXX")
    candidates = [explicit] if explicit else ["c++", "g++", "clang++", "bisheng++", "bisheng"]
    if not explicit and env.get("ASCEND_HOME_PATH"):
        directory = Path(env["ASCEND_HOME_PATH"]) / "tools/bisheng_compiler/bin"
        candidates.extend(str(directory / name) for name in ("bisheng++", "bisheng"))
    failures = []
    for name in candidates:
        compiler = shutil.which(name, path=env.get("PATH"))
        if compiler is None:
            failures.append(f"{name}: not found")
            continue
        # c++ -> ccache is valid; selecting bare ccache is not a compiler.
        if Path(compiler).name in {"ccache", "sccache"}:
            failures.append(f"{name}: select a C++ compiler, not a standalone cache launcher")
            continue
        compiler = str(Path(compiler).absolute())
        try:
            version = subprocess.check_output([compiler, "--version"], stderr=subprocess.STDOUT, timeout=30)
        except (OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            failures.append(f"{name}: --version failed ({type(exc).__name__})")
            continue
        return compiler, version
    prefix = "Explicit CXX is unusable" if explicit else "No runnable Host C++ compiler found"
    raise RuntimeError(f"{prefix}. Set CXX to a working Host C++ compiler executable. Tried: " + "; ".join(failures))


def framework_configuration():
    """Direct uses Torch in both Dispatch modes. Share the same ABI with optional components."""
    try:
        import torch
        import torch_npu
    except ImportError as exc:
        raise RuntimeError("Native builds require torch and torch_npu in the build environment") from exc
    identity = dict(
        torch=torch.__version__,
        torch_npu=torch_npu.__version__,
        torch_cxx11_abi=bool(torch._C._GLIBCXX_USE_CXX11_ABI),
    )
    paths = {
        "Torch_DIR": str(Path(torch.__file__).parent / "share/cmake/Torch"),
        "TORCH_NPU_PATH": str(Path(torch_npu.__file__).parent),
    }
    return identity, paths


def deepjit_headers():
    dependency = ROOT / "third-party/deep_jit"
    if not (dependency / "include/deep_jit/backend/ascend/backend.hpp").is_file():
        raise RuntimeError("JIT builds require DeepJIT headers; initialize the third-party/deep_jit submodule")
    return {
        path.relative_to(dependency).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted((dependency / "include").rglob("*"))
        if path.is_file()
    }


def build_configuration(environment=None):
    env = os.environ if environment is None else environment
    if platform.system() != "Linux":
        raise RuntimeError("Native wheels require Linux with an Ascend SDK")
    if env.get("DEEPEP_NPU_ARCH") != "Ascend950":
        raise RuntimeError("DEEPEP_NPU_ARCH must be Ascend950; other targets are unqualified")
    dispatch_jit = dispatch_jit_enabled(env)
    megamoe = env.get("DEEPEP_BUILD_MEGAMOE", "OFF")
    timer = env.get("DEEPEP_MEGAMOE_TIMER", "OFF")
    if megamoe not in {"ON", "OFF"} or timer not in {"ON", "OFF"}:
        raise RuntimeError("MegaMoE build options accept ON or OFF only")
    megamoe_enabled = megamoe == "ON"
    if timer == "ON" and not megamoe_enabled:
        raise RuntimeError("MegaMoE timer requires DEEPEP_BUILD_MEGAMOE=ON")

    forward_schedule = env.get("DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE", "0")
    if forward_schedule not in ("0", "1"):
        raise RuntimeError("DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE must be 0 or 1")
    ep_gmm_fused = enabled("DEEPEP_BUILD_EP_GMM_FUSED", env)
    lineinfo = ep_gmm_fused and enabled("DEEPEP_LINEINFO", env)
    result = {"arch": "Ascend950", "python": sys.version, "machine": platform.machine()}
    default_shmem = ROOT / "third-party/shmem/install/shmem"

    result["build_type"] = env.get("DEEPEP_BUILD_TYPE", "RelWithDebInfo" if lineinfo else "Release")
    result["clos_debug"] = enabled("DEEPEP_CLOS_DEBUG", env)
    if result["build_type"] not in {"Release", "RelWithDebInfo", "Debug"}:
        raise RuntimeError("DEEPEP_BUILD_TYPE must be Release, RelWithDebInfo or Debug")
    for name, header in (
        ("ASCEND_HOME_PATH", "include/acl/acl.h"),
        ("SHMEM_ROOT", "include/host/shmem_host_def.h"),
    ):
        value = env.get(name, str(default_shmem) if name == "SHMEM_ROOT" else None)
        if not value or not (Path(value) / header).is_file():
            hint = "; for bundled SHMEM run python scripts/build_shmem.py first" if name == "SHMEM_ROOT" else ""
            raise RuntimeError(f"{name} must name an installed SDK containing {header}{hint}")
        result[name] = str(Path(value).resolve())
    sdk_root = Path(result["SHMEM_ROOT"])
    lock = json.loads((ROOT / "dependencies.lock.json").read_text(encoding="utf-8"))
    library = sdk_root / "lib/libshmem.so"
    if not library.is_file():
        raise RuntimeError(f"SHMEM SDK is missing {library}")
    sdk = validate_shmem_sdk(sdk_root, lock["shmem"])
    result["shmem"] = {
        "metadata_mode": sdk.get("metadata_mode", "fixed"),
        "revision": sdk["revision"],
        "sha256": {
            path.relative_to(sdk_root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in shmem_sdk_inputs(sdk_root)
        },
    }
    result["pybind11"] = __import__("pybind11").__version__
    if result["pybind11"] != lock["python_build"]["pybind11"]:
        raise RuntimeError("pybind11 version differs from dependencies.lock.json")
    version_file = Path(result["ASCEND_HOME_PATH"]) / "compiler/version.info"
    versions = dict(line.split("=", 1) for line in version_file.read_text().splitlines() if "=" in line)
    actual = versions.get("Version", "")
    release = re.fullmatch(r"(\d+)\.(\d+)(?:\.(\d+))?(?:[.+-].*)?", actual)
    minimum = tuple(int(part) for part in lock["cann_version"].split("."))
    if release is None or tuple(int(part or 0) for part in release.groups()) < minimum:
        raise RuntimeError(f"This runtime build requires CANN >= {lock['cann_version']}; detected {actual!r}")
    result["cann"] = {
        "version": versions["Version"],
        "timestamp": versions.get("timestamp", "unknown"),
    }
    result["source_version"] = (ROOT / "VERSION").read_text().strip()
    result["source_sha256"] = source_fingerprint(deepjit=dispatch_jit or megamoe_enabled)
    result["dispatch_jit_enabled"] = dispatch_jit
    framework, result["framework_paths"] = framework_configuration()
    result["direct"] = dict(framework, topk_idx_bits=64)
    if dispatch_jit:
        result["dispatch_jit"] = dict(
            framework,
            headers=deepjit_headers(),
            mesh_dispatch_abi=4,
            direct_jit_abi=6,
            direct_device_schema="transport-v4",
        )
    compiler, compiler_version = find_host_compiler(env)
    result["compiler_path"] = compiler
    result["megamoe"] = {
        "enabled": megamoe_enabled,
        "timer": timer == "ON",
        "bf16_forward_schedule": forward_schedule,
    }
    if megamoe_enabled:
        if not dispatch_jit:
            result["megamoe"]["deepjit_headers"] = deepjit_headers()
        catlass = Path(env.get("CATLASS_ROOT", str(ROOT / "third-party/catlass")))
        if not (catlass / "include/catlass/gemm/tile/copy_l1_to_l0a.hpp").is_file():
            raise RuntimeError(
                "MegaMoE requires CATLASS: run git submodule update --init --recursive, "
                "or set CATLASS_ROOT; see experiments/megamoe/README.md"
            )
        revision = subprocess.check_output(["git", "-C", str(catlass), "rev-parse", "HEAD"], text=True).strip()
        if revision != lock["megamoe"]["catlass_revision"]:
            raise RuntimeError("MegaMoE CATLASS revision differs from dependencies.lock.json")
        result["CATLASS_ROOT"] = str(catlass.resolve())
        result["megamoe"].update(torch=framework["torch"], torch_npu=framework["torch_npu"], catlass=revision)
    result["compiler_sha256"] = hashlib.sha256(Path(compiler).read_bytes()).hexdigest()
    result["compiler_version_sha256"] = hashlib.sha256(compiler_version).hexdigest()
    print(f"Host C++ compiler: {compiler}", flush=True)
    cmake = shutil.which("cmake", path=env.get("PATH"))
    if cmake is None:
        raise RuntimeError("CMake must be installed and available on PATH")
    result["cmake_path"] = str(Path(cmake).resolve())
    result["cmake_version"] = subprocess.check_output([cmake, "--version"], text=True, timeout=30).splitlines()[0]
    # Keep the virtualenv path even when its executable symlinks to system Python.
    result["python_executable"] = str(Path(sys.executable).absolute())
    result["build_environment"] = {
        name: env.get(name, "")
        for name in (
            "CXXFLAGS",
            "LDFLAGS",
            "CPPFLAGS",
            "CPATH",
            "CPLUS_INCLUDE_PATH",
            "LIBRARY_PATH",
            "CMAKE_GENERATOR",
            "CMAKE_GENERATOR_PLATFORM",
            "CMAKE_GENERATOR_TOOLSET",
            "CMAKE_PREFIX_PATH",
        )
    }
    device_compiler = Path(result["ASCEND_HOME_PATH"]) / "tools/bisheng_compiler/bin/bisheng"
    if not device_compiler.is_file():
        raise RuntimeError("Device kernels require CANN Bisheng with -xasc support")
    result["device_compiler_sha256"] = hashlib.sha256(device_compiler.read_bytes()).hexdigest()
    for relative in ("include/shmem.h", "src/device/gm2gm/shmemi_device_cc.h"):
        if not (sdk_root / relative).is_file():
            raise RuntimeError(f"Kernels require the full installed SHMEM Device SDK: missing {relative}")
    result["ep_gmm_fused"] = {
        "enabled": ep_gmm_fused,
        "lineinfo": lineinfo,
    }
    if ep_gmm_fused:
        result["ep_gmm_fused"].update(framework, shmem_revision=result["shmem"]["revision"])
        source = Path(env.get("SHMEM_SOURCE_PATH", ROOT / "third-party/shmem"))
        result["ep_gmm_fused_paths"] = {
            "CATCCOS_SOURCE_PATH": str(Path(env.get("CATCCOS_SOURCE_PATH", ROOT / "third-party/catccos")).resolve()),
            "SHMEM_SOURCE_PATH": str(source.resolve()),
        }
    return result


class VariantBuild(ConfiguredBuild):
    def finalize_options(self):
        # Keep the core, MegaMoE and Timer builds in separate staging directories.
        megamoe = os.environ.get("DEEPEP_BUILD_MEGAMOE", "OFF") == "ON"
        timer = os.environ.get("DEEPEP_MEGAMOE_TIMER", "OFF") == "ON"
        variant = "megamoe-timer" if megamoe and timer else ("megamoe" if megamoe else "core")
        self.build_base = str(Path(self.build_base) / variant)
        super().finalize_options()


def bundle_kernel_sources(destination, configuration):
    """Share a single SDK snapshot across Dispatch and optional MegaMoE."""
    kernel_src = destination / "_kernel_src"
    if kernel_src.is_symlink():
        raise RuntimeError(f"Refusing to replace linked kernel staging: {kernel_src}")
    if kernel_src.exists():
        shutil.rmtree(kernel_src)
    megamoe = configuration["megamoe"]["enabled"]
    needs_sdk = configuration["dispatch_jit_enabled"] or megamoe
    shmem_source = Path(configuration["SHMEM_ROOT"])
    for relative, digest in configuration["shmem"]["sha256"].items():
        # An AOT-only wheel still needs the same runtime library used at link time.
        if not needs_sdk and relative != "lib/libshmem.so":
            continue
        if relative.startswith("lib/"):
            target = destination / ".libs" / Path(relative).name
        else:
            target = kernel_src / "shmem" / relative
        if relative != "lib/libshmem.so":  # Already copied by bundle_shmem_runtime.
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(shmem_source / relative, target)
        if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
            raise RuntimeError(f"SHMEM SDK changed during packaging: {relative}")
    if not megamoe:
        return
    catlass = Path(configuration["CATLASS_ROOT"])
    for sub in ("include", "examples/common"):
        source = catlass / sub
        if not source.is_dir():
            raise RuntimeError(f"MegaMoE runtime compilation requires CATLASS at {source}")
        shutil.copytree(source, kernel_src / "megamoe" / "catlass" / sub, dirs_exist_ok=True)
    checked_run(
        [
            sys.executable,
            ROOT / "experiments/megamoe/scripts/prepare_jit_headers.py",
            "--csrc",
            ROOT / "experiments/megamoe/csrc",
            "--catlass",
            catlass,
            "--shmem",
            shmem_source,
            "--output",
            kernel_src / "megamoe",
        ]
    )


def jit_source_paths():
    """Canonical installed source closure for Mesh and Direct Dispatch JIT."""
    manifest = ROOT / "cmake/DispatchJitSources.txt"
    return {Path(name) for name in manifest.read_text(encoding="utf-8").splitlines()} | {Path("DeepJIT.LICENSE")}


def packaged_jit_sources(destination, *, enabled=True):
    """Record the complete installed payload; reject incomplete or stale staging."""
    root = destination / "jit"
    if root.is_symlink():
        raise RuntimeError(f"Refusing to replace linked JIT staging: {root}")
    expected = jit_source_paths() if enabled else set()
    actual = {path.relative_to(root) for path in root.rglob("*") if path.is_file()}
    # CMake overlays a reused wheel staging directory. Retire only intact files
    # listed by that build, after confirming the new payload is complete.
    retired = actual - expected
    if retired and expected <= actual:
        try:
            previous = json.loads((destination / "_build_info.json").read_text(encoding="utf-8"))["jit_sources"]
        except (FileNotFoundError, ValueError, KeyError, TypeError):
            previous = {}
        if isinstance(previous, dict) and all(
            (root / path).resolve() == root.resolve() / path
            and previous.get(path.as_posix()) == hashlib.sha256((root / path).read_bytes()).hexdigest()
            for path in retired
        ):
            for path in retired:
                (root / path).unlink()
            actual -= retired
    if actual != expected:
        raise RuntimeError(
            "Incomplete or stale Device JIT payload: "
            f"missing={sorted(map(str, expected - actual))}, unexpected={sorted(map(str, actual - expected))}"
        )
    if not enabled and root.is_dir():
        # Only remove empty directories left behind by verified, retired files.
        for path in sorted(root.rglob("*"), reverse=True):
            path.rmdir()
        root.rmdir()
    return {path.as_posix(): hashlib.sha256((root / path).read_bytes()).hexdigest() for path in sorted(expected)}


def publish_source_native(destination, *, dispatch_jit=True, megamoe=False):
    """Expose a complete build to imports from the checkout, without mixing wheels.

    Keep a private, persistent copy: setuptools staging can be temporary or be
    overwritten by a later build. Switch all existing links through one anchor.
    This does not run when installing a prebuilt wheel.
    """
    package = ROOT / "deep_ep"
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    names = [
        "_C" + suffix,
        "_clos_C" + suffix,
        "libdeepep_kernels.so",
        "libdeepep_clos_kernels.so",
        "libdeepep_instances.so",
        "_build_info.json",
    ]
    # Source imports must use the JIT headers from the same completed build as
    # the native extension, even after setuptools removes its staging directory.
    required = names.copy()
    required.extend(Path(".libs") / name for name in SHMEM_RUNTIME_LIBRARIES)
    directories = {".libs"}
    if dispatch_jit:
        directories.add("jit")
        required.extend(Path("jit") / name for name in sorted(jit_source_paths()))
    if dispatch_jit or megamoe:
        directories.add("_kernel_src")
        required.append("_kernel_src/shmem/include/shmem.h")
    for name in required:
        if not (destination / name).is_file():
            raise RuntimeError(f"Incomplete native build: {destination / name}")
    names.extend(sorted(directories))
    anchor = package / ".native-build"
    storage = ROOT / "build" / "source-native"
    if anchor.exists() and not anchor.is_symlink():
        raise RuntimeError(f"Refusing to replace non-link source artifact: {anchor}")
    if anchor.is_symlink() and anchor.resolve().parent != storage.resolve():
        raise RuntimeError(f"Refusing to replace unmanaged source anchor: {anchor}")
    managed = {}
    for path in package.iterdir():
        if path.is_symlink() and path.readlink() == Path(".native-build") / path.name:
            managed[path.name] = path
    for name in names:
        path = package / name
        if (path.exists() or path.is_symlink()) and name not in managed:
            raise RuntimeError(f"Refusing to replace unmanaged source artifact: {path}")
    storage.mkdir(parents=True, exist_ok=True)
    snapshot = Path(tempfile.mkdtemp(prefix="build-", dir=storage)).resolve()
    for name in names:
        if name in directories:
            shutil.copytree(destination / name, snapshot / name)
        else:
            shutil.copy2(destination / name, snapshot / name)
    # Install new names before publishing the completed snapshot. Old names use
    # the previous snapshot until the anchor is atomically replaced.
    for name in names:
        if name not in managed:
            (package / name).symlink_to(Path(".native-build") / name, target_is_directory=name in directories)
    pending = snapshot / "anchor"
    pending.symlink_to(os.path.relpath(snapshot, package), target_is_directory=True)
    os.replace(pending, anchor)
    for name, path in managed.items():
        if name not in names:
            path.unlink()
    print(f"Prepared source native links in {package}")


class CMakeBuild(build_ext):
    def run(self):
        # Check before setuptools temporarily clears inplace during run().
        ep_gmm_fused = enabled("DEEPEP_BUILD_EP_GMM_FUSED")
        megamoe = os.environ.get("DEEPEP_BUILD_MEGAMOE", "OFF") == "ON"
        if (ep_gmm_fused or megamoe) and (self.inplace or self.editable_mode):
            component = "EP_GMM_FUSED" if ep_gmm_fused else "MEGAMOE"
            raise RuntimeError(f"{component} requires a wheel; editable/inplace builds are not supported")
        self._publish_source_links = not (self.inplace or self.editable_mode)
        super().run()

    def build_extension(self, ext):
        import pybind11

        configuration = build_configuration()
        dispatch_jit = configuration["dispatch_jit_enabled"]
        megamoe = configuration["megamoe"]
        ep_gmm_fused = configuration.get("ep_gmm_fused", {}).get("enabled", False)
        fingerprint = build_cache_key(configuration)
        directory = Path(self.build_temp).resolve() / fingerprint
        destination = Path(self.get_ext_fullpath(ext.name)).resolve().parent
        default_jobs = os.environ.get("MAX_JOBS", "4") if ep_gmm_fused else "4"
        jobs = os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL", default_jobs)
        if not jobs.isdecimal() or not 1 <= int(jobs) <= 64:
            raise RuntimeError("CMAKE_BUILD_PARALLEL_LEVEL must be in [1, 64]")
        cmake = configuration["cmake_path"]
        directory.mkdir(parents=True, exist_ok=True)
        arguments = [
            cmake,
            "-S",
            ROOT,
            "-B",
            directory,
            f"-DCMAKE_BUILD_TYPE={configuration['build_type']}",
            f"-DDEEPEP_DEVICE_JOBS={jobs}",
            f"-DDEEPEP_CLOS_DEBUG={'ON' if configuration.get('clos_debug') else 'OFF'}",
            f"-DPython_EXECUTABLE={sys.executable}",
            f"-Dpybind11_DIR={pybind11.get_cmake_dir()}",
            f"-DDEEPEP_DISPATCH_JIT={'ON' if dispatch_jit else 'OFF'}",
            f"-DDEEPEP_TORCH_CXX11_ABI={int(configuration['direct']['torch_cxx11_abi'])}",
            f"-DCMAKE_CXX_COMPILER={configuration['compiler_path']}",
            f"-DASCEND_HOME_PATH={configuration['ASCEND_HOME_PATH']}",
            f"-DSHMEM_ROOT={configuration['SHMEM_ROOT']}",
            f"-DDEEPEP_BUILD_MEGAMOE={'ON' if megamoe.get('enabled', False) else 'OFF'}",
            f"-DDEEPEP_MEGAMOE_TIMER={'ON' if megamoe.get('timer', False) else 'OFF'}",
            f"-DCATLASS_ROOT={configuration.get('CATLASS_ROOT', '')}",
            f"-DDEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE={megamoe.get('bf16_forward_schedule', '0')}",
            f"-DDEEPEP_BUILD_EP_GMM_FUSED={'ON' if ep_gmm_fused else 'OFF'}",
            f"-DCMAKE_INSTALL_PREFIX={destination}",
        ]
        arguments.extend(f"-D{name}={value}" for name, value in configuration["framework_paths"].items())
        if ep_gmm_fused:
            arguments.extend(
                [
                    f"-DPython3_EXECUTABLE={sys.executable}",
                    f"-DDEEPEP_EXTENSION_SUFFIX={sysconfig.get_config_var('EXT_SUFFIX')}",
                    *(f"-D{name}={value}" for name, value in configuration["ep_gmm_fused_paths"].items()),
                ]
            )
        checked_run(arguments)
        checked_run([cmake, "--build", directory, "--parallel", jobs])
        checked_run([cmake, "--install", directory])
        # A reused setuptools build_lib may still contain the former library.
        (destination / "libdeepep_notify.so").unlink(missing_ok=True)
        # Elastic implementation/layout modules now live under buffers/.
        for operation in ("notify", "dispatch", "combine"):
            for suffix in (".py", "_layout.py"):
                (destination / f"_{operation}{suffix}").unlink(missing_ok=True)
        # Deployment metadata contains identities/hashes, never build-machine paths.
        info = {
            key: value
            for key, value in configuration.items()
            if key
            not in {
                "ASCEND_HOME_PATH",
                "SHMEM_ROOT",
                "CATLASS_ROOT",
                "compiler_path",
                "ep_gmm_fused_paths",
                "framework_paths",
                "cmake_path",
                "python_executable",
                "build_environment",
            }
        }
        info["compiler"] = json.loads((directory / "compiler-info.json").read_text())
        info.update(json.loads((directory / "capabilities.json").read_text(encoding="utf-8")))
        sources = packaged_jit_sources(destination, enabled=dispatch_jit)
        if dispatch_jit:
            info["jit_sources"] = sources
        info["shmem_runtime"] = bundle_shmem_runtime(configuration["SHMEM_ROOT"], destination)
        bundle_kernel_sources(destination, configuration)
        (destination / "_build_info.json").write_text(
            json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if ep_gmm_fused:
            experiment = ROOT / "experiments/ep_gmm_fused"
            component = destination.parent / "deep_ep_experimental/ep_gmm_fused"
            for name in ("NOTICE.md", "upstream.json"):
                shutil.copy2(experiment / name, component / name)
            (component / "LICENSE").unlink(missing_ok=True)
            component_info = dict(
                configuration["ep_gmm_fused"],
                npu_arch="dav-3510",
                python=sys.version,
                platform=platform.platform(),
                upstream=json.loads((experiment / "upstream.json").read_text())["commit"],
            )
            (component / "_build_info.json").write_text(
                json.dumps(component_info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
        # Run only after every native artifact and its build identity is ready.
        if getattr(self, "_publish_source_links", not (self.inplace or self.editable_mode)):
            publish_source_native(destination, dispatch_jit=dispatch_jit, megamoe=megamoe["enabled"])
