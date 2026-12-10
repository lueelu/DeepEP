"""Single-NPU printf/trap smoke test; run explicitly, outside a training job."""
import argparse
import ctypes
import os
from pathlib import Path
import re
import subprocess
import sys


EXPECTED_FAILURE = 86


def check_result(case, returncode, log):
    """A device error alone is NOT proof that the guard printed."""
    if case == "valid":
        return (returncode == 0 and "NOTIFY_CHECK_VALID_OK" in log
                and "DEEPEP_NOTIFY_ADDRESS_ERROR" not in log
                and "DEEPEP_NOTIFY_COPY" not in log)
    reason = "gm_range" if case == "gm" else "ub_range"
    errors = [line for line in log.splitlines() if "DEEPEP_NOTIFY_ADDRESS_ERROR" in line]
    copies = [line for line in log.splitlines() if "DEEPEP_NOTIFY_COPY" in line]
    if returncode != EXPECTED_FAILURE or "NOTIFY_CHECK_EXPECTED_DEVICE_ERROR" not in log:
        return False
    if len(errors) != 1 or len(copies) != 1:
        return False
    fields = dict(re.findall(r"(\w+)=([^\s]+)", errors[0]))
    copy = dict(re.findall(r"(\w+)=([^\s]+)", copies[0]))
    try:
        return (fields["reason"] == reason and fields["rank"] == "0" and fields["core"] == "0"
                and fields["call"] == "1" and fields["instance"] == "0"
                and re.search(r"notify_dispatch\.cpp:\d+$", fields["site"]) is not None
                and int(fields["bytes"]) == 128 and int(fields["capacity"]) == 96
                and int(fields["address"], 16) == int(fields["base"], 16)
                and int(fields["address"], 16) == int(copy["src" if case == "gm" else "dst"], 16)
                and copy["blockLen"] == "128" and copy["blockCount"] == "1"
                and copy["srcStride"] == "0" and copy["dstStride"] == "0")
    except (KeyError, ValueError):
        return False


def run_child(case, device):
    import torch
    import torch_npu  # noqa: F401
    from deep_ep.backends.direct._native import load_native_module

    native = load_native_module()
    library = Path(native.__file__).resolve().parent / "libdeepep_clos_kernels.so"
    torch.npu.set_device(device)
    dll = ctypes.CDLL(str(library))
    launch = dll.notify_address_check_test_kernel_do
    launch.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    launch.restype = None
    expected = torch.arange(128, dtype=torch.uint8)
    source = expected.to(f"npu:{device}")
    target = torch.zeros_like(source)
    # Setup must succeed before any expected error is accepted.
    torch.npu.synchronize()
    print(f"NOTIFY_CHECK_LAUNCH case={case} library={library} "
          f"src=0x{source.data_ptr():x} dst=0x{target.data_ptr():x}", flush=True)
    launch(torch.npu.current_stream().npu_stream, source.data_ptr(), target.data_ptr(),
           {"valid": 0, "gm": 1, "ub": 2}[case])
    try:
        torch.npu.synchronize()
    except RuntimeError as exc:
        if case == "valid":
            raise
        print(f"NOTIFY_CHECK_EXPECTED_DEVICE_ERROR {exc}", flush=True)
        sys.stderr.flush()
        # Do not run further device work/destructors in this deliberately trapped
        # process. The parent launches the next case in a fresh process.
        os._exit(EXPECTED_FAILURE)
    if case != "valid":
        raise RuntimeError("negative case completed without the expected device trap")
    assert torch.equal(target.cpu(), expected)
    print("NOTIFY_CHECK_VALID_OK", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("notify-check-test-logs"))
    parser.add_argument("--timeout", type=int, default=120, help="seconds per child process")
    parser.add_argument("--child", choices=("valid", "gm", "ub"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        run_child(args.child, args.device)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    for case in ("valid", "gm", "ub"):
        command = [sys.executable, "-u", str(Path(__file__).resolve()), "--child", case,
                   "--device", str(args.device)]
        path = args.output / f"{case}.log"
        with path.open("w", encoding="utf-8") as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=args.timeout)
            except subprocess.TimeoutExpired:
                raise SystemExit(f"FAIL {case}: timeout; retained {path}") from None
        if not check_result(case, result.returncode, path.read_text(encoding="utf-8", errors="replace")):
            raise SystemExit(f"FAIL {case}: missing/mismatched evidence (exit={result.returncode}); see {path}. "
                             "A runtime error without both device log lines does not pass this test.")
        print(f"PASS {case}: {path}", flush=True)


if __name__ == "__main__":
    main()
