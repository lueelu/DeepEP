# Copyright (c) 2026, Lu Lu
# Modified by SimpleBrightMan 2026

"""Normalize MegaMoE URMA device headers for runtime DeepJIT compilation."""

import argparse
import re
from pathlib import Path
import shutil
import sys

BACKENDS = (("urma", "mega_moe_urma"),)
INCLUDE = re.compile(r'(?P<lead>\s*#\s*include\s+)"(?P<name>[^"\n]+)"(?P<tail>\s*(?://[^\n]*)?)')

EXTERNAL_PREFIXES = (
    "kernel_operator.h",
    "kernel_operator_list_tensor_intf.h",
    "kernel_tiling/",
    "lib/",
    "op_common/",
    "adv_api/",
    "basic_api/",
    "c_api/",
    "tensor_api/",
    "version/",
    "catlass/",
    "tla/",
    "shmem.h",
)


def normalize_file(text, source, csrc, backend, external_roots):
    lines = text.splitlines(keepends=True)
    normalized = []
    for line in lines:
        match = INCLUDE.match(line)
        if match is None:
            normalized.append(line)
            continue
        name = match.group("name")
        target = resolve(name, source, csrc, backend, external_roots)
        if target is None:
            if name.startswith(EXTERNAL_PREFIXES):
                target = name
            else:
                raise RuntimeError(f"unresolved device include in {source}: {name}")
        normalized.append(f"{match.group('lead')}<{target}>{match.group('tail')}")
    return "".join(normalized)


def resolve(name, source, csrc, backend, external_roots):
    if name.startswith("kernels/"):
        candidate = csrc / name
        return name if candidate.is_file() else None
    for base in (source.parent, csrc / "kernels" / backend, csrc / "kernels", csrc):
        candidate = base / name
        if candidate.is_file():
            resolved = candidate.resolve()
            if resolved == csrc.parents[2] / "csrc/common/megamoe_combine_config.hpp":
                return "kernels/megamoe_combine_config.hpp"
            if not resolved.is_relative_to(csrc):
                return name
            return resolved.relative_to(csrc).as_posix()
    for root in external_roots:
        if (root / name).is_file():
            return name
    return None


def prepare(csrc, output, catlass, shmem):
    csrc = csrc.resolve()
    kernels = csrc / "kernels"
    if not kernels.is_dir():
        raise RuntimeError(f"missing device headers: {kernels}")
    external_roots = []
    if catlass is not None:
        catlass = catlass.resolve()
        external_roots.extend([catlass / "include", catlass / "examples/common"])
        for root in external_roots:
            if not root.is_dir():
                raise RuntimeError(f"missing CATLASS include root: {root}")
    if shmem is not None:
        shmem = shmem.resolve()
        for sub in ("include", "src"):
            if not (shmem / sub).is_dir():
                raise RuntimeError(f"missing SHMEM include root: {shmem / sub}")
            external_roots.append(shmem / sub)
    headers = [kernels / "mega_moe/quantized/epilogue/quant/deepinfer_swiglu_quant.hpp"]
    for sub in ("mega_moe_urma", "mega_moe_common"):
        subdir = kernels / sub
        if subdir.is_dir():
            headers.extend(
                sorted(path for path in subdir.rglob("*") if path.is_file() and path.suffix in {".h", ".hpp"})
            )
    if not headers:
        raise RuntimeError(f"no URMA device headers under {kernels}")
    output = output.resolve()
    for view, backend in BACKENDS:
        view_root = output / view / "kernels"
        if view_root.exists():
            shutil.rmtree(view_root)
        for path in headers:
            relative = path.relative_to(kernels)
            target = view_root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            text = path.read_text(encoding="utf-8")
            target.write_text(normalize_file(text, path, csrc, backend, external_roots), encoding="utf-8", newline="\n")
        protocol = csrc.parents[2] / "csrc/common/megamoe_combine_config.hpp"
        if protocol.is_file():
            shutil.copyfile(protocol, view_root / "megamoe_combine_config.hpp")
        verify(view_root)
    print(f"Prepared URMA device header view for {len(headers)} headers under {output}")


def verify(view_root):
    for path in view_root.rglob("*"):
        if not path.is_file() or path.suffix not in {".h", ".hpp"}:
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            if INCLUDE.match(line):
                raise RuntimeError(f"quoted include survived normalization in {path}: {line.strip()}")
            name = re.match(r"\s*#\s*include\s+<(?P<name>[^>\n]+)>", line)
            if name and name.group("name").startswith("kernels/"):
                if not (view_root.parent / name.group("name")).is_file():
                    raise RuntimeError(f"missing normalized include in {path}: {name.group('name')}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csrc", required=True, type=Path, help="project csrc directory")
    parser.add_argument("--catlass", type=Path, help="CATLASS checkout with include and examples/common")
    parser.add_argument("--shmem", type=Path, help="installed SHMEM SDK with include and src")
    parser.add_argument("--output", required=True, type=Path, help="destination for the urma/ view")
    args = parser.parse_args(argv)
    prepare(args.csrc, args.output, args.catlass, args.shmem)
    return 0


if __name__ == "__main__":
    sys.exit(main())
