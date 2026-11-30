import shutil
import subprocess
from pathlib import Path

import pytest


def test_cq_only_doorbell(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++ compiler")
    for header in ("kernel_operator.h", "shmem.h"):
        (tmp_path / header).touch()
    source = Path(__file__).with_name("check_roce_progress.cpp")
    exe = tmp_path / "progress.exe"
    subprocess.run([compiler, "-std=c++17", "-I", tmp_path, "-I", source.parents[1] / "csrc", source, "-o", exe], check=True)
    subprocess.run([exe], check=True)
