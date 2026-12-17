"""SDK-free checks for dependency hashing and warm package-path reuse."""

import hashlib
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from deep_ep import _jit as jit


def legacy_signature(roots):
    digest = hashlib.sha256()
    for index, root in enumerate(roots):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                name = f"{index}/{path.relative_to(root).as_posix()}".encode()
                data = path.read_bytes()
                digest.update(len(name).to_bytes(8, "little") + name)
                digest.update(len(data).to_bytes(8, "little") + data)
    return digest.hexdigest()


def tree(tmp_path):
    root = tmp_path / "sdk"
    (root / "a/sub").mkdir(parents=True)
    for relative, data in [
        ("a.txt", b"root"),
        ("a/z.h", b"header"),
        ("a/sub/x.hpp", b"nested"),
        (".hidden", b""),
        ("a-b", b"dash"),
    ]:
        (root / relative).write_bytes(data)
    return root


@pytest.mark.parametrize("layout", ["root", "nested-first", "parent-first", "duplicate"])
def test_signature_byte_stream_is_compatible(tmp_path, layout):
    root = tree(tmp_path)
    roots = {
        "root": [root],
        "nested-first": [root / "a", root, root / "a/sub"],
        "parent-first": [root, root / "a", root / "a/sub"],
        "duplicate": [root, root],
    }[layout]
    signature = jit.content_signature(roots)
    assert signature == legacy_signature(roots)
    moved = root.rename(tmp_path / "relocated")
    assert signature == jit.content_signature([moved / path.relative_to(root) for path in roots])


def test_overlap_reads_each_file_once(tmp_path, monkeypatch):
    root = tree(tmp_path)
    roots = [root / "a", root, root / "a/sub", root]
    expected = legacy_signature(roots)
    counts = {}
    original = Path.read_bytes

    def read(path):
        counts[path] = counts.get(path, 0) + 1
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    assert jit.content_signature(roots) == expected
    assert len(counts) == 5 and set(counts.values()) == {1}


def test_same_size_same_timestamp_content_change_invalidates(tmp_path):
    root = tree(tmp_path)
    path = root / "a/z.h"
    original = path.stat()
    before = jit.content_signature([root, root / "a"])
    path.write_bytes(b"edited")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    assert path.stat().st_size == original.st_size
    assert jit.content_signature([root, root / "a"]) != before


def test_file_add_remove_and_rename_invalidate(tmp_path):
    root = tree(tmp_path)
    before = jit.content_signature([root])
    added = root / "new.h"
    added.write_bytes(b"")
    after = jit.content_signature([root])
    assert after != before
    added.unlink()
    assert jit.content_signature([root]) == before
    (root / "a.txt").rename(root / "renamed.txt")
    assert jit.content_signature([root]) != before


def test_linked_include_tree_and_cycle(tmp_path):
    root = tree(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "outside.h").write_bytes(b"original")
    try:
        (root / "alias.h").symlink_to(root / "a/z.h")
        (root / "linked-dir").symlink_to(outside, target_is_directory=True)
        (tmp_path / "root-link").symlink_to(root, target_is_directory=True)
        (root / "broken.h").symlink_to(root / "absent.h")
    except OSError:
        pytest.skip("symlink creation is unavailable")
    (outside / "back").symlink_to(root, target_is_directory=True)
    original = jit.content_signature([root])
    assert jit.content_signature([tmp_path / "root-link"]) == original
    (outside / "outside.h").write_bytes(b"outside modification")
    assert jit.content_signature([root]) != original


@pytest.fixture
def dynamic_sdk(jit_package):
    package, sdk, cann, native, record = jit_package
    (cann / "asc/include/adv_api").mkdir(parents=True)
    (sdk / "include/host_device/shmem_common_macros.h").write_text("#define ACLSHMEM_DYNAMIC_META 1\n")
    (sdk / "src/host_device/shmem_device_symbol.h").write_bytes(b"registrar header")
    (package / ".libs/libshmem_device.a").write_bytes(b"first")
    native.shmem_dynamic_meta = True
    record()
    return sdk, package, native, record


@pytest.mark.parametrize("directory", ["jit", "jit/direct"])
def test_configuration_keeps_special_paths(jit_package, directory):
    package, _, cann, native, _ = jit_package
    (cann / "asc/include/adv_api").mkdir(parents=True)
    moved = package.rename(package.with_name("用户 job@2 (op)'s"))
    native.shmem_library_path = lambda: str(moved / ".libs/libshmem.so")
    includes, _ = jit._configuration(native, moved, include_directory=directory)
    assert includes[0] == str(moved.resolve() / directory)


@pytest.mark.parametrize("directory", ["jit", "jit/direct"])
@pytest.mark.parametrize("available", ["include", "x86_64-linux/include"])
def test_configuration_with_one_cann_include_tree(jit_package, directory, available):
    package, _, cann, native, _ = jit_package
    (cann / "asc/include/adv_api").mkdir(parents=True)
    include = cann / available
    missing = cann / ("x86_64-linux/include" if available == "include" else "include")
    missing.rmdir()
    header = include / "rt.h"
    header.write_bytes(b"v1")
    includes, signature = jit._configuration(native, package, include_directory=directory)
    assert includes[1] == str(include.resolve())
    assert str(missing.resolve()) not in includes
    header.write_bytes(b"v2")
    assert jit._configuration(native, package, include_directory=directory)[1] != signature


def test_configuration_hashes_cann_alias_only_once(jit_package, monkeypatch):
    package, _, cann, native, _ = jit_package
    (cann / "asc/include/adv_api").mkdir(parents=True)
    arch = cann / "x86_64-linux/include"
    (arch / "test.h").write_bytes(b"header")
    (cann / "include").rmdir()
    try:
        (cann / "include").symlink_to(arch, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation is unavailable")
    seen = []
    original = jit.content_signature

    def capture(roots):
        seen.extend(roots)
        return original(roots)

    monkeypatch.setattr(jit, "content_signature", capture)
    includes, _ = jit._configuration(native, package)
    assert includes[1:3] == [str(cann.resolve() / "include"), str(arch.resolve())]
    assert seen == [arch.resolve(), cann.resolve() / "compiler/tikcpp", cann.resolve() / "asc/include/adv_api"]


def test_fixed_sdk_header_identity(jit_package, monkeypatch):
    package, sdk, cann, native, record = jit_package
    (cann / "asc/include/adv_api").mkdir(parents=True)
    monkeypatch.setenv("SHMEM_ROOT", "/unrelated/system/sdk")
    header = sdk / "src/device_simt/shmem_device_simt_instance.h"
    for directory in ("jit", "jit/direct"):
        includes, _ = jit._configuration(native, package, include_directory=directory)
        assert str(sdk / "src") in includes
    header.write_bytes(b"changed SIMT header")
    with pytest.raises(RuntimeError, match="shmem_device_simt_instance.h"):
        jit._configuration(native, package)
    record()
    (sdk / "include/shmem.h").write_bytes(b"wrong SDK")
    with pytest.raises(RuntimeError, match="shmem.h"):
        jit._configuration(native, package)


def test_dynamic_device_archive_participates_in_jit_cache_identity(dynamic_sdk):
    sdk, package, dynamic, record = dynamic_sdk
    fixed = SimpleNamespace(shmem_dynamic_meta=False, shmem_library_path=dynamic.shmem_library_path)
    with pytest.raises(RuntimeError, match="metadata mode"):
        jit._configuration(fixed, package)
    _, first = jit._configuration(dynamic, package)
    archive = package / ".libs/libshmem_device.a"
    archive.unlink()
    with pytest.raises(RuntimeError, match="libshmem_device.a"):
        jit._configuration(dynamic, package)
    archive.write_bytes(b"other")
    with pytest.raises(RuntimeError, match="differs from the installed wheel: lib/libshmem_device.a"):
        jit._configuration(dynamic, package)
    record()  # The new wheel was built with this archive.
    assert jit._configuration(dynamic, package)[1] != first
    (sdk / "include/host_device/shmem_common_macros.h").write_text("#define ACLSHMEM_DYNAMIC_META 0\n")
    with pytest.raises(RuntimeError, match="shmem_common_macros.h"):
        jit._configuration(dynamic, package)


@pytest.mark.parametrize(
    "part,relative",
    [
        ("package", ".libs/libshmem.so"),
        ("sdk", "src/host_device/shmem_device_symbol.h"),
        ("sdk", "include/host_device/shmem_common_macros.h"),
        ("sdk", "include/new_shadowing_header.h"),
    ],
)
def test_same_mode_shmem_inputs_must_match_installed_wheel(dynamic_sdk, part, relative):
    sdk, package, dynamic, _ = dynamic_sdk
    path = (sdk if part == "sdk" else package) / relative
    with path.open("ab") as stream:
        stream.write(b"// SDK B keeps the same metadata mode.\n")
    with pytest.raises(RuntimeError, match=r"installed wheel: .*" + path.name):
        jit._configuration(dynamic, package)


def test_dynamic_wheel_requires_build_identity(dynamic_sdk):
    _, package, dynamic, _ = dynamic_sdk
    (package / "_build_info.json").unlink()
    with pytest.raises(RuntimeError, match="dynamic SHMEM build identity"):
        jit._configuration(dynamic, package)


def test_prepare_resolves_package_only_once_and_retries_initialization(monkeypatch):
    jit._library_root.cache_clear()
    resolves = []
    original = Path.resolve

    def resolve(path, *args, **kwargs):
        resolves.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", resolve)
    calls = []

    def initialize(module, root):
        calls.append(root)
        if len(calls) == 1:
            raise RuntimeError("temporary SDK failure")

    monkeypatch.setattr(jit, "initialize", initialize)
    prepared = []
    module = SimpleNamespace(
        dispatch_jit_abi=4,
        prepare_dispatch_jit=prepared.append,
    )
    with pytest.raises(RuntimeError, match="temporary"):
        jit.prepare(module, 2)
    jit.prepare(module, 2)
    jit.prepare(module, 32)
    assert len(resolves) == 1
    assert len(calls) == 3 and prepared == [2, 32]
    jit._library_root.cache_clear()
