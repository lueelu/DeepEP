"""Collect runtime provenance or decode an extracted DeepEP fault trace GM region."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess

MAGIC = 0x4450455046540001
KINDS = (
    "invalid", "enter", "copy_issue", "copy_returned", "dependency_enter",
    "dependency_returned", "collective_enter", "collective_returned", "wqe",
    "doorbell_enter", "doorbell_returned", "quiet_enter", "quiet_returned",
    "wait_enter", "wait_observed", "exit", "mapping", "scalar_read", "scalar_write",
)


def file_id(text: str) -> int:
    value = 14695981039346656037
    for byte in text.encode():
        value = ((value ^ byte) * 1099511628211) & ((1 << 64) - 1)
    return value


def source_map(root: Path) -> dict[int, str]:
    result = {}
    for path in (root / "csrc").rglob("*"):
        if path.suffix not in (".h", ".hpp", ".cpp"):
            continue
        relative = path.relative_to(root).as_posix()
        for spelling in (relative, "./" + relative, path.resolve().as_posix()):
            result[file_id(spelling)] = relative
    return result


def decode(data: bytes, cores: int, capacity: int, files: dict[int, str]):
    stride = (8 + capacity * 24) * 8
    if cores <= 0 or capacity <= 0 or len(data) != cores * stride:
        raise ValueError("capture size does not match launch cores/capacity")
    for core in range(cores):
        base = core * stride
        header = struct.unpack_from("<8Q", data, base)
        if header[0] == 0:
            yield {"core": core, "status": "no_published_records"}
            continue
        if header[0] != MAGIC or header[4] != capacity or header[5] != core:
            raise ValueError(f"invalid trace header for core {core}")
        yield {"core": core, "call": header[1], "status": "header", "published": header[2],
               "dropped": header[3], "complete_history": header[3] == 0}
        # Inspect all committed slots, including a record whose header cursor
        # publication was interrupted. Zero commit words are never decoded.
        for index in range(capacity):
            words = struct.unpack_from("<24Q", data, base + 64 + index * 192)
            if words[0] == 0:
                continue
            if words[0] != index + 1 or words[1] != header[1] or words[20] != core:
                yield {"core": core, "index": index, "status": "torn_or_stale_record"}
                continue
            record = {
                "core": core, "call": words[1], "index": index,
                "file": files.get(words[2], f"unresolved_file_id:{words[2]:016x}"),
                "line": words[3], "kind": KINDS[words[4]] if words[4] < len(KINDS) else "unknown",
                "cycle": words[5], "src": hex(words[6]), "dst": hex(words[7]),
                "length": words[8], "blocks": words[9], "src_stride": words[10], "dst_stride": words[11],
                "src_space": words[12] & 255, "dst_space": (words[12] >> 8) & 255,
                "peer": words[13], "qp": words[14], "sq_state": hex(words[15]),
                "expected": words[16], "observed": words[17], "copy_format": words[18],
                "element_bytes": words[19],
            }
            # Exact contiguous extent is available for one-block copies/WQEs.
            # Preserve the original multi-block strides for SDK-specific decoding.
            if words[4] in (8, 17, 18):
                record["contiguous_bytes"] = words[8]
            elif words[4] == 2 and words[9] == 1:
                units = {1: 1, 2: 32, 3: words[19]}
                if words[18] in units:
                    record["contiguous_bytes"] = words[8] * units[words[18]]
            yield record


def match_regions(record: dict, regions: list[dict]) -> None:
    if "contiguous_bytes" not in record:
        return
    size = record["contiguous_bytes"]
    for endpoint in ("src", "dst"):
        address = int(record[endpoint], 16)
        record[endpoint + "_regions"] = [
            {"name": region["name"], "offset": address - region["address"],
             "capacity": region["bytes"], "fits": size <= region["bytes"] - (address - region["address"])}
            for region in regions
            if region["address"] <= address < region["address"] + region["bytes"]
        ]
        # An unmatched address can be UB, remote SHMEM or an unrecorded allocation.
        # It is never classified as out of bounds merely for being unmatched.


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
    (output / "sites.json").write_text(json.dumps(source_map(root), indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    grab = actions.add_parser("collect")
    grab.add_argument("--pid", type=int, required=True)
    grab.add_argument("--source", type=Path, required=True)
    grab.add_argument("--output", type=Path, required=True)
    grab.add_argument("--artifact", type=Path, action="append", default=[])
    read = actions.add_parser("decode")
    read.add_argument("capture", type=Path)
    read.add_argument("--cores", type=int, required=True)
    read.add_argument("--capacity", type=int, required=True)
    read.add_argument("--source", type=Path, required=True)
    read.add_argument("--host-log", type=Path)
    read.add_argument("--sites", type=Path)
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
    else:
        regions = {}
        if args.host_log:
            for line in args.host_log.read_text().splitlines():
                entry = json.loads(line)
                if entry.get("event") == "region":
                    regions.setdefault(entry["call"], []).append(entry)
        files = source_map(args.source)
        if args.sites:
            files.update({int(key): value for key, value in json.loads(args.sites.read_text()).items()})
        for record in decode(args.capture.read_bytes(), args.cores, args.capacity, files):
            match_regions(record, regions.get(record.get("call"), []))
            print(json.dumps(record))


if __name__ == "__main__":
    main()
