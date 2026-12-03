import ctypes as C
from collections import Counter

import torch
import torch_npu

torch.npu.set_device(0)

acl = C.CDLL("libascendcl.so")
memcpy = acl.aclrtMemcpy
memcpy.argtypes = [C.c_void_p, C.c_size_t, C.c_void_p, C.c_size_t, C.c_int]
memcpy.restype = C.c_int
H2D = 1  # ACL_MEMCPY_HOST_TO_DEVICE

# where produces [0, 257, 2, 259, ...]; H2D writes -7 everywhere.
e = 256
a_cpu = torch.arange(e, dtype=torch.int32)
b_cpu = a_cpu + e
mask_cpu = a_cpu.remainder(2).eq(0)
expected_where = torch.where(mask_cpu, a_cpu, b_cpu)
expected_h2d = torch.full_like(a_cpu, -7)

a = a_cpu.to("npu:0")
b = b_cpu.to("npu:0")
mask = mask_cpu.to("npu:0")
dst = torch.empty_like(a)
nbytes = dst.numel() * dst.element_size()
dst_ptr = dst.data_ptr()
src_ptr = expected_h2d.data_ptr()

# Warm up the exact op and retire all setup writes before the experiment.
torch.where(mask, a, b, out=dst)
torch.npu.synchronize()
assert torch.equal(dst.cpu(), expected_where)

# Backlog writes use a separate tensor. Only the final where writes dst.
scratch = torch.empty_like(dst)

def raw_h2d():
    rc = memcpy(dst_ptr, nbytes, src_ptr, nbytes, H2D)
    if rc != 0:
        raise RuntimeError(f"aclrtMemcpy returned {rc}")

for mode in ("raw", "drained_raw", "tensor_copy"):
    counts = Counter()
    for _ in range(50):
        # A third, distinct pattern rules out stale results from the last trial.
        dst.fill_(-99)
        torch.npu.synchronize()

        for _ in range(32):
            torch.where(mask, a, b, out=scratch)

        torch.where(mask, a, b, out=dst)  # Host submits this writer first.

        if mode == "raw":
            raw_h2d()
        elif mode == "drained_raw":
            torch.npu.synchronize()
            raw_h2d()
        else:
            dst.copy_(expected_h2d, non_blocking=False)

        torch.npu.synchronize()
        got = dst.cpu()
        if torch.equal(got, expected_where):
            counts["where_last"] += 1
        elif torch.equal(got, expected_h2d):
            counts["h2d_last"] += 1
        else:
            counts["other"] += 1
            if counts["other"] == 1:
                print(mode, "unexpected values:", got[:16].tolist())

    print(mode, dict(counts))

# 结果
"""
raw {'where_last': 49, 'h2d_last': 1}
drained_raw {'h2d_last': 50}
tensor_copy {'h2d_last': 50}
"""
