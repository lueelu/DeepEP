"""Collect notify fault binaries/source or symbolize a version-corrected fault PC."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect(pid: int, root: Path, output: Path, extra: list[Path]) -> None:
    output.mkdir(parents=True, exist_ok=False)
    proc = Path("/proc") / str(pid)
    maps = (proc / "maps").read_text()
    (output / "maps.txt").write_text(maps)
    (output / "cmdline.bin").write_bytes((proc / "cmdline").read_bytes())
    libraries = set(extra)
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and any(name in fields[5] for name in ("deepep", "shmem", "_clos_C", "deep_ep/_C")):
            libraries.add(Path(fields[5]))
    manifest = {"pid": pid, "files": [], "source": str(root.resolve())}
    for path in sorted(libraries):
        entry = {"path": str(path)}
        if path.is_file():
            digest = sha256(path)
            target = output / (digest[:16] + "-" + path.name)
            shutil.copy2(path, target)
            entry.update(sha256=digest, artifact=target.name)
        else:
            entry["error"] = "unavailable; loaded bytes not recovered"
        manifest["files"].append(entry)
    for command, filename in ((["rev-parse", "HEAD"], "commit.txt"),
                              (["diff", "HEAD", "--binary"], "source.patch"),
                              (["status", "--porcelain"], "status.txt")):
        result = subprocess.run(["git", "-C", str(root), *command], capture_output=True, check=True)
        (output / filename).write_bytes(result.stdout)
    shutil.copytree(root / "csrc", output / "source" / "csrc")
    for name in ("dependencies.lock.json", "CMakeLists.txt"):
        if (root / name).exists():
            shutil.copy2(root / name, output / name)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    grab = actions.add_parser("collect")
    grab.add_argument("--pid", type=int, required=True)
    grab.add_argument("--source", type=Path, required=True)
    grab.add_argument("--output", type=Path, required=True)
    grab.add_argument("--artifact", type=Path, action="append", default=[])
    pc = actions.add_parser("pc")
    pc.add_argument("--elf", type=Path, required=True)
    pc.add_argument("--addr2line", type=Path, required=True)
    pc.add_argument("--address", required=True, help="ELF-relative address from version-matched PC decoding")
    args = parser.parse_args()
    if args.action == "collect":
        collect(args.pid, args.source, args.output, args.artifact)
    elif args.action == "pc":
        int(args.address, 16)
        subprocess.run([str(args.addr2line), "-f", "-C", "-i", "-e", str(args.elf), args.address], check=True)


if __name__ == "__main__":
    main()
