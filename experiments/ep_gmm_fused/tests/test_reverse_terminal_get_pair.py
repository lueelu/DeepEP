"""Run production R001 helpers against asynchronous SHMEM queue mocks."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


def test_reverse_terminal_get_pair(tmp_path):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        raise unittest.SkipTest("C++17 compiler required for reverse GET completion tests")
    component = Path(__file__).resolve().parents[1]
    (tmp_path / "catlass").mkdir()
    (tmp_path / "catlass/catlass.hpp").write_text(
        "#pragma once\n#define CATLASS_DEVICE\n#define CATLASS_HOST_DEVICE\n"
        "#define __gm__\n#define __ubuf__\nconstexpr int PIPE_S = 0;\n",
        encoding="utf-8",
    )
    (tmp_path / "shmem.h").write_text(
        """#pragma once
#include <cstddef>
#include <cstdint>
namespace Mock {
void Post(uint8_t*, uint8_t*, size_t, uint32_t, uint32_t);
void Quiet(uint32_t, uint32_t);
void MteQuiet();
void Signal(int32_t*, int32_t, int, uint32_t);
}
constexpr int ACLSHMEM_SIGNAL_ADD = 1;
template<class T, int Pipe>
void aclshmemx_udma_qp_get_nbi(T* dst, T* src, T*, uint32_t bytes, uint32_t peer, int qp, int)
{ Mock::Post(reinterpret_cast<uint8_t*>(dst), reinterpret_cast<uint8_t*>(src), bytes, peer, qp); }
template<class T, int Pipe>
void aclshmemx_udma_qp_put_nbi(T* dst, T* src, T*, uint32_t bytes, uint32_t peer, int qp, int)
{ Mock::Post(reinterpret_cast<uint8_t*>(dst), reinterpret_cast<uint8_t*>(src), bytes, peer, qp); }
inline void aclshmemx_udma_qp_quiet(uint32_t peer, uint32_t qp) { Mock::Quiet(peer, qp); }
inline void aclshmemx_mte_quiet() { Mock::MteQuiet(); }
inline void aclshmemx_signal_op(int32_t* dst, int32_t value, int op, uint32_t peer)
{ Mock::Signal(dst, value, op, peer); }
""",
        encoding="utf-8",
    )
    binary = tmp_path / ("terminal-get.exe" if sys.platform == "win32" else "terminal-get")
    subprocess.run(
        [compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{tmp_path}",
         f"-I{component / 'csrc/grouped_mat_mul_all_to_allv_udma/ascend950'}",
         f"-I{component / 'csrc/catccos_overlay/include'}",
         str(component / "tests/reverse_terminal_get_pair.cpp"), "-o", str(binary)],
        check=True, capture_output=True, timeout=60,
    )
    subprocess.run([str(binary)], check=True, timeout=30)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="reverse-get-pair-") as directory:
        test_reverse_terminal_get_pair(Path(directory))
    print("Production reverse GET pairing / asynchronous SHMEM CPU checks passed.")
