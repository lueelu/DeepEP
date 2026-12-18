# Copyright (c) 2026, Lu Lu
"""Dispatch JIT configuration and Mesh kernel preparation."""

import hashlib
import json
from collections import Counter
from functools import lru_cache
import os
from pathlib import Path
import platform
from threading import Lock

_initialization_lock = Lock()


def content_signature(roots):
    """Hash SDK contents in include-root order, including directory aliases."""
    roots = [Path(root).resolve() for root in roots]
    for root in roots:
        if not root.is_dir():
            raise RuntimeError(f"Dispatch JIT dependency directory is missing: {root}")
    inventories = {}
    for root in sorted(set(roots), key=lambda path: len(path.parts)):
        parent = next((path for path in inventories if root.is_relative_to(path)), None)
        if parent is not None:
            inventories[root] = tuple(path for path in inventories[parent] if path.is_relative_to(root))
            continue
        pending, files = [(root, set())], []
        while pending:
            directory, parents = pending.pop()
            stat = directory.stat()
            identity = stat.st_dev, stat.st_ino
            if identity in parents:
                continue  # A directory symlink points back to an ancestor.
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir():
                        pending.append((Path(entry.path), parents | {identity}))
                    elif entry.is_file():
                        files.append(Path(entry.path))
        inventories[root] = tuple(sorted(files))
    remaining = Counter(path for root in roots for path in inventories[root])
    shared = {}
    digest = hashlib.sha256()
    for index, root in enumerate(roots):
        prefix_length = len(root.parts)
        for path in inventories[root]:
            # Inventory membership already establishes this root prefix. Taking
            # the suffix avoids pathlib's repeated ancestor walk per entry.
            relative_name = "/".join(path.parts[prefix_length:])
            name = f"{index}/{relative_name}".encode()
            data = shared.get(path)
            if data is None:
                data = path.read_bytes()
                if remaining[path] > 1:
                    shared[path] = data
            digest.update(len(name).to_bytes(8, "little"))
            digest.update(name)
            digest.update(len(data).to_bytes(8, "little"))
            digest.update(data)
            remaining[path] -= 1
            if not remaining[path]:
                shared.pop(path, None)
    return digest.hexdigest()


@lru_cache(maxsize=1)
def _library_root():
    """Resolve the installed package once, without import-time filesystem work."""
    return Path(__file__).resolve().parent


def initialize(module, library_root):
    with _initialization_lock:
        return _initialize(module, str(library_root))


def preload_mesh(module, *, low_latency=False):
    """Prepare Mesh entries before submission so ranks can exchange preparation failures."""
    dynamic = getattr(module, "shmem_dynamic_meta", False)
    if dynamic or low_latency:
        initialize(module, _library_root())
    if dynamic:
        module.preload_mesh_dispatch_jit()
    if low_latency:
        module.prepare_mesh_ll_dispatch_jit()


@lru_cache(maxsize=None)
def _initialize(module, library_root):
    if getattr(module, "dispatch_jit_abi", None) != 4:
        raise RuntimeError("The installed DeepEP extension lacks Mesh Dispatch JIT ABI 4; rebuild the package")
    includes, signature = _configuration(module, library_root)
    module.init_dispatch_jit(str(Path(library_root).resolve()), includes, signature)


def _file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _shmem_signature(module, package, sdk):
    """Validate one bundled SDK snapshot for both the fixed and mixed-code loaders."""
    mode = "dynamic" if getattr(module, "shmem_dynamic_meta", False) else "fixed"
    info_path = package / "_build_info.json"
    try:
        identity = json.loads(info_path.read_text(encoding="utf-8"))["shmem"]
        expected = identity["sha256"]
        if not isinstance(expected, dict):
            raise ValueError("missing SHMEM hashes")
    except (OSError, KeyError, ValueError, TypeError) as exc:
        raise RuntimeError(f"Missing or invalid {mode} SHMEM build identity: {info_path}") from exc
    if identity.get("metadata_mode") != mode:
        raise RuntimeError("Dispatch JIT SHMEM metadata mode differs from the installed native extension")

    library = package / ".libs/libshmem.so"
    if Path(module.shmem_library_path()).resolve() != library.resolve():
        raise RuntimeError("Dispatch JIT must use the loaded wheel's SHMEM library")
    files = {p.relative_to(sdk).as_posix(): p for p in sdk.rglob("*") if p.is_file()}
    files["lib/libshmem.so"] = library
    if mode == "dynamic":
        files["lib/libshmem_device.a"] = package / ".libs/libshmem_device.a"
    if files.keys() != expected.keys():
        raise RuntimeError(
            f"SHMEM SDK inputs differ from the installed wheel: {sorted(files.keys() ^ expected.keys())}"
        )
    for name, path in files.items():
        if not path.is_file() or _file_sha256(path) != expected[name]:
            raise RuntimeError(f"SHMEM SDK differs from the installed wheel: {name}")
    return json.dumps([mode, platform.machine(), expected], sort_keys=True)


def _configuration(module, library_root, *, include_directory="jit"):
    """DeepJIT tracks reachable operator sources. Hash the common SDK inputs here."""
    library_root = Path(library_root).resolve()
    cann_root = os.environ.get("ASCEND_HOME_PATH") or os.environ.get("ASCEND_TOOLKIT_HOME")
    if not cann_root:
        raise RuntimeError("Dispatch JIT requires ASCEND_HOME_PATH or ASCEND_TOOLKIT_HOME")
    cann, shmem = Path(cann_root).resolve(), library_root / "_kernel_src/shmem"
    sdk_identity = _shmem_signature(module, library_root, shmem)
    tikcpp = cann / "compiler/tikcpp"
    arch_include = cann / f"{platform.machine()}-linux/include"
    includes = [
        library_root / include_directory,
        cann / "include",
        arch_include,
        tikcpp,
        tikcpp / "tikcfw",
        tikcpp / "tikcfw/impl",
        tikcpp / "tikcfw/interface",
        shmem / "include",
        shmem / "src",
        shmem / "src/device",
        shmem / "src/device_simt",
    ]
    rt_candidates = [
        cann / "include/runtime",
        cann / "include/experiment/runtime",
        cann / "include",
        cann / "include/acl/runtime",
        cann / "runtime/include",
        arch_include / "runtime",
        arch_include / "experiment/runtime",
        arch_include / "acl/runtime",
        arch_include,
        cann / "pkg_inc/runtime",
        cann / f"{platform.machine()}-linux/pkg_inc/runtime",
        cann / f"{platform.machine()}-linux/runtime/include",
    ]
    compatibility = next((path for path in rt_candidates if (path / "rt.h").is_file()), None)
    if compatibility is not None and compatibility not in includes:
        includes.append(compatibility)
    if not includes[0].is_dir():
        raise RuntimeError(f"Missing Dispatch JIT source directory: {includes[0]}")
    includes = [path for path in includes if path.is_dir()]
    asc_candidates = [
        cann / f"{platform.machine()}-linux/asc/include/adv_api",
        cann / "asc/include/adv_api",
        cann / "aarch64-linux/asc/include/adv_api",
    ]
    asc_include = next((path for path in asc_candidates if path.is_dir()), None)
    if asc_include is None:
        raise RuntimeError(f"Ascend adv_api include directory is missing under {cann}")
    includes.append(asc_include)
    # An SDK may expose only its top-level include tree or only its architecture-specific tree.
    roots = [root for root in (cann / "include", arch_include, tikcpp, asc_include) if root in includes]
    if compatibility is not None and not any(compatibility.is_relative_to(root) for root in roots):
        roots.append(compatibility)
    # CANN's include may point to the architecture include directory. Hash it once, keeping the compiler search order.
    roots = list(dict.fromkeys(root.resolve() for root in roots))
    signature = hashlib.sha256((content_signature(roots) + sdk_identity).encode()).hexdigest()
    return [str(path) for path in includes], signature


def prepare(module, world):
    """Prepare the Mesh HT program for the current process group on this device."""
    if type(world) is not int or world < 2 or world > 512 or world & (world - 1):
        raise ValueError("Dispatch JIT world must be a power of two from 2 to 512")
    initialize(module, _library_root())
    return module.prepare_dispatch_jit(world)
