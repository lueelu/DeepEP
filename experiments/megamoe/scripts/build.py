# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

"""Prepare pinned dependencies, build and install one wheel in the active Python environment."""

import argparse
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from build_shmem import cann_version, prepare  # noqa: E402


def prepare_shmem(root, rebuild, env):
    requested = env.get("DEEPEP_HNS_1825_PI_ON_CHIP")
    if requested is None:
        return prepare(root, rebuild=rebuild, if_needed=True)
    if requested not in ("0", "1"):
        raise ValueError("DEEPEP_HNS_1825_PI_ON_CHIP must be 0 or 1")
    # Pass the firmware override only to SHMEM's configure invocation. Keep
    # upstream's source checks, SDK reuse checks and any caller toolchain.
    source = root / "third-party/shmem"
    cmake = shlex.quote(shutil.which("cmake", path=env.get("PATH")))
    with tempfile.TemporaryDirectory(prefix="ep32-shmem-") as tools:
        wrapper = Path(tools) / "cmake"
        wrapper.write_text(
            f'#!/bin/sh\nif [ "$PWD" = {shlex.quote(str(source / "build"))} ] && [ "$1" != "--build" ]; then\n'
            f'  exec {cmake} -DACLSHMEMI_HNS_1825_PI_ON_CHIP={requested} "$@"\nfi\nexec {cmake} "$@"\n'
        )
        wrapper.chmod(0o755)
        command = [sys.executable, str(root / "scripts/build_shmem.py"), "--if-needed"]
        if rebuild:
            command.append("--rebuild")
        subprocess.run(command, cwd=root, env=dict(env, PATH=tools + os.pathsep + env["PATH"]), check=True)


def check_ep32_wheel(wheel):
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
    kernels = "deep_ep/_kernel_src/megamoe/mte/kernels/mega_moe_ep32/"
    required = {"deep_ep_experimental/megamoe/weights.py", kernels + "common/megamoe_combine_config.hpp",
                kernels + "stage/mega_moe_hierarchical_dispatch.hpp"}
    if missing := required - names:
        raise RuntimeError(f"Incomplete EP32 wheel: {sorted(missing)}")
    if any(name.endswith("libmegamoe_ep32_kernel.so") or "/_ep32_C." in name for name in names):
        raise RuntimeError("Stale EP32 shared library in the unified MegaMoE wheel")


def build(root=ROOT, *, rebuild_shmem=False, rdma_backend=None):
    if rdma_backend not in (None, "HNS_1825"):
        raise ValueError("The pinned SHMEM SDK requires HNS_1825")
    root = Path(root).resolve()
    if platform.system() != "Linux" or sys.version_info < (3, 11):
        raise RuntimeError("Build requires Linux and Python >= 3.11")
    lock = json.loads((root / "dependencies.lock.json").read_text(encoding="utf-8"))
    cann_version(lock["cann_version"])
    env = dict(os.environ)
    env.setdefault("DEEPEP_NPU_ARCH", lock["target"])
    env.setdefault("DEEPEP_BUILD_MEGAMOE", "ON")
    env.setdefault("DEEPEP_MEGAMOE_TIMER", env["DEEPEP_BUILD_MEGAMOE"])
    beta, timer = env["DEEPEP_BUILD_MEGAMOE"], env["DEEPEP_MEGAMOE_TIMER"]
    if beta not in {"ON", "OFF"} or timer not in {"ON", "OFF"} or (beta == "OFF" and timer == "ON"):
        raise ValueError("Build options must be ON/OFF; timer requires MegaMoE")
    if env["DEEPEP_NPU_ARCH"] != lock["target"]:
        raise ValueError(f"This build requires {lock['target']}")
    for tool in ("git", "bash", "cmake", env.get("CXX", "c++")):
        if not shutil.which(tool):
            raise RuntimeError(f"Required build tool not found: {tool}")
    for name in ("SHMEM_ROOT", "CATLASS_ROOT"):
        if name in env:
            path = Path(env[name])
            path = path if path.is_absolute() else root / path
            if not env[name] or not path.is_dir():
                raise ValueError(f"{name} must be an existing dependency directory")
            env[name] = str(path.resolve())
    if beta == "ON" and "CATLASS_ROOT" not in env:
        raise RuntimeError("MegaMoE requires explicit CATLASS_ROOT; CATLASS is no longer a submodule")
    if rebuild_shmem and "SHMEM_ROOT" in env:
        raise ValueError("--rebuild-shmem only rebuilds the bundled SDK; unset SHMEM_ROOT first")

    # Git 的 HTTPS helper 使用系统库，避免加载 Python/CANN 环境中的 OpenSSL 等动态库。
    git_env = dict(env)
    for name in ("LD_LIBRARY_PATH", "LD_PRELOAD"):
        git_env.pop(name, None)

    def run(command, *, cwd=root):
        print("[BUILD] " + shlex.join(map(str, command)), flush=True)
        subprocess.run(command, cwd=cwd, env=git_env if command[0] == "git" else env, check=True)

    # 提前发现框架缺失；不安装或升级用户的 Torch/CANN 环境。
    if beta == "ON":
        run([sys.executable, "-c", "import torch, torch_npu; print(torch.__version__, torch_npu.__version__)"])

    def submodule(name, revision):
        source = root / "third-party" / name
        if not (source / ".git").exists():
            run(["git", "submodule", "update", "--init", "--recursive", "--", f"third-party/{name}"])

        # 不对已初始化子模块自动 checkout，避免覆盖用户修改或隐藏版本漂移。
        def git(*args):
            return subprocess.check_output(["git", "-C", str(source), *args], env=git_env, text=True).strip()

        if git("rev-parse", "HEAD") != revision or git("status", "--porcelain", "--untracked-files=normal"):
            raise RuntimeError(f"{source} must be clean and pinned to {revision}; review it before updating")

    if "SHMEM_ROOT" not in env:
        submodule("shmem", lock["shmem"]["revision"])
    run([sys.executable, "-m", "pip", "install", "-r", str(root / "requirements-build.txt")])
    if "SHMEM_ROOT" not in env:
        prepare_shmem(root, rebuild_shmem, env)
        env["SHMEM_ROOT"] = str(root / "third-party/shmem/install/shmem")
    env["LD_LIBRARY_PATH"] = str(Path(env["SHMEM_ROOT"]) / "lib") + ":" + env.get("LD_LIBRARY_PATH", "")
    # 复用与外部 SDK 同样走原有完整预检，主构建仍只有一个 CMake/wheel 路径。
    sys.path.insert(0, str(ROOT))
    from build_support import build_configuration

    configuration = build_configuration(env)
    requested = env.get("DEEPEP_HNS_1825_PI_ON_CHIP")
    if requested is not None and str(configuration["shmem"]["build"].get("hns_1825_pi_on_chip")) != requested:
        raise RuntimeError("SHMEM doorbell mode differs from DEEPEP_HNS_1825_PI_ON_CHIP; rebuild the SDK")
    (root / "dist").mkdir(exist_ok=True)
    wheel_dir = Path(tempfile.mkdtemp(prefix="build-", dir=root / "dist"))
    run([sys.executable, "-m", "pip", "wheel", ".", "--no-build-isolation", "--no-deps", "-w", str(wheel_dir)])
    wheels = list(wheel_dir.glob("ascend_deepep-*.whl"))
    if len(wheels) != 1:
        raise RuntimeError(f"Expected exactly one ascend-deepep wheel in {wheel_dir}, found {len(wheels)}")
    if beta == "ON":
        check_ep32_wheel(wheels[0])
    run([sys.executable, "-m", "pip", "install", "--force-reinstall", "--no-deps", str(wheels[0])])
    probe = "from deep_ep._native import require_native; require_native('build smoke')"
    if beta == "ON":
        probe += ("; import torch, torch_npu; from deep_ep_experimental.megamoe.api import _extension, _ep32_transport; "
                  "_ep32_transport(_extension())")
    # -I 不从源码目录/PYTHONPATH 导入；这里只加载扩展，不分配 NPU 或启动通信。
    run([sys.executable, "-I", "-c", probe], cwd=wheel_dir)
    print(f"[BUILD] Installed: {wheels[0]}", flush=True)
    print("[BUILD] Before running tests in your shell (bash cannot export to its parent):")
    print(f'export LD_LIBRARY_PATH={shlex.quote(str(Path(env["SHMEM_ROOT"]) / "lib"))}:"${{LD_LIBRARY_PATH:-}}"')
    return wheels[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--rebuild-shmem",
        action="store_true",
        help="Regenerate bundled SHMEM build/install; stop all users of that SDK first",
    )
    parser.add_argument("--rdma-backend", choices=("HNS_1825",))
    args = parser.parse_args()
    build(rebuild_shmem=args.rebuild_shmem, rdma_backend=args.rdma_backend)
