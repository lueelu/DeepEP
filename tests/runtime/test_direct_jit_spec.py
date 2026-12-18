"""SDK-free Direct JIT registry and real CPU-preprocessor entry isolation checks.

The preprocessing uses empty SDK header stubs. It proves which original device
entry bodies reach Bisheng, not that CANN compiles or executes those bodies.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
DIRECT = ROOT / "csrc/direct"
KERNELS = sorted((DIRECT / "kernels").rglob("*.cpp"))
GLOBAL = re.compile(r"__global__\s+__aicore__\s+void\s+(\w+)\s*\(")


@pytest.fixture(scope="module")
def compiler():
    value = shutil.which("g++") or shutil.which("clang++")
    if not value:
        pytest.skip("Requires a host C++ compiler")
    return value


@pytest.fixture(scope="module")
def registry(compiler, tmp_path_factory):
    directory = tmp_path_factory.mktemp("direct-jit-spec")
    source = directory / "registry.cpp"
    source.write_text(
        r"""
#include <cassert>
#include <iostream>
#include <string>
#include <jit/spec.hpp>
using namespace ascend_deepep::direct_jit;
int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "source") {
        std::cout << source(descriptor(parse_transport(argv[2])));
        return 0;
    }
    for (const auto invalid : {"", "mesh_clos", "auto", "MTE", "udma;anything"}) {
        bool rejected = false;
        try { parse_transport(invalid); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    bool rejected = false;
    try { descriptor(static_cast<Transport>(42)); }
    catch (const std::invalid_argument&) { rejected = true; }
    assert(rejected);
    assert(descriptors.size() == 2);
    for (const auto* name : {"mte", "udma"}) {
        const auto transport = parse_transport(name);
        const auto& item = descriptor(transport);
        assert(item.transport == transport);
        std::cout << name << '\t' << item.source_path << '\t' << item.symbol << '\t' << item.ub_bytes << '\n';
    }
}
""",
        encoding="utf-8",
    )
    binary = directory / ("registry.exe" if sys.platform == "win32" else "registry")
    subprocess.run(
        [compiler, "-std=c++17", "-DASCEND_DEEPEP_ARCH=3510", "-I" + str(DIRECT), str(source), "-o", str(binary)],
        check=True,
        timeout=60,
    )
    records = {}
    for line in subprocess.check_output([str(binary)], text=True, timeout=30).splitlines():
        transport, path, symbol, ub = line.split("\t")
        records[transport] = {"path": path, "symbol": symbol, "ub": int(ub)}
    return binary, records


@pytest.fixture(scope="module")
def preprocess_root(tmp_path_factory):
    directory = tmp_path_factory.mktemp("direct-device-preprocess")
    for source in KERNELS:
        destination = directory / source.relative_to(DIRECT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        for included in re.findall(r'^#include [<"]([^>"]+)[>"]', source.read_text(), re.MULTILINE):
            stub = directory / included
            stub.parent.mkdir(parents=True, exist_ok=True)
            stub.touch()
    return directory


def preprocess(compiler, directory, source, *flags):
    return subprocess.check_output(
        [compiler, "-E", "-P", "-x", "c++", "-nostdinc", *flags, "-I" + str(directory), "-"],
        input=source,
        text=True,
        timeout=30,
    )


def test_registry_contains_only_payload_dispatch_and_keeps_other_device_entries(registry):
    _, records = registry
    original = [symbol for path in KERNELS for symbol in GLOBAL.findall(path.read_text())]
    assert len(original) == len(set(original))
    assert "kernel_trace_clock" in GLOBAL.findall((DIRECT / "kernels/kernel_trace.cpp").read_text())
    assert set(records) == {"mte", "udma"}
    assert {item["symbol"] for item in records.values()} == {"direct_dispatch_kernel", "direct_dispatch_udma_kernel"}
    for item in records.values():
        assert item["symbol"] in GLOBAL.findall((DIRECT / item["path"]).read_text())
        assert item["ub"] == 216 * 1024 - 64


@pytest.mark.parametrize("transport", ["mte", "udma"])
def test_jit_preprocessing_keeps_one_selected_entry_and_no_aot_wrappers(transport, registry, compiler, preprocess_root):
    binary, records = registry
    generated = subprocess.check_output([str(binary), "source", transport], text=True, timeout=30)
    assert generated == f"#include <{records[transport]['path']}>\n"
    compiled = preprocess(compiler, preprocess_root, generated)
    assert GLOBAL.findall(compiled) == [records[transport]["symbol"]]
    assert not re.search(r"\b\w+_kernel_do\s*\(", compiled)
    assert "<<<" not in compiled
    assert "direct_multi_instance_abi_" not in compiled
    assert "direct_aot_dispatch_split_abi_" not in compiled


@pytest.mark.parametrize("transport", ["mte", "udma"])
def test_shared_module_preprocessing_uses_selected_bisheng_wrapper(transport, registry, compiler, preprocess_root):
    binary, records = registry
    generated = subprocess.check_output([str(binary), "source", transport], text=True, timeout=30)
    compiled = preprocess(compiler, preprocess_root, "#define DEEPEP_JIT_SHARED_MODULE 1\n" + generated)
    symbol = records[transport]["symbol"]
    assert GLOBAL.findall(compiled) == [symbol]
    assert f"{symbol}<<<" in compiled
    assert "static void LaunchSharedPayload(" in compiled
    # jit_thunk.h is stubbed in this preprocess-only test. The host-bridge test
    # exercises the actual export macro and argument unpacking separately.
    assert f"DEEPEP_DIRECT_EXPORT_JIT_THUNK({symbol}, LaunchSharedPayload)" in compiled
    assert not re.search(r"extern \"C\" .*?void direct_dispatch_\w+_do\(", compiled)


def test_non_dispatch_aot_preprocessing_retains_original_entries(registry, compiler, preprocess_root):
    _, records = registry
    payloads = {DIRECT / item["path"] for item in records.values()}
    for path in KERNELS:
        if path in payloads:
            continue
        original = path.read_text()
        compiled = preprocess(compiler, preprocess_root, f"#include <{path.relative_to(DIRECT).as_posix()}>\n")
        assert GLOBAL.findall(compiled) == GLOBAL.findall(original), path
        assert compiled.count("<<<") == original.count("<<<"), path


def test_udma_trace_selects_the_upstream_implementation_with_identical_arguments(registry, compiler, preprocess_root):
    binary, _ = registry
    generated = subprocess.check_output([str(binary), "source", "udma"], text=True, timeout=30)
    compiled = preprocess(compiler, preprocess_root, "#define DEEPEP_JIT_SHARED_MODULE 1\n" + generated)
    compact = " ".join(compiled.split())
    args = (
        "x, x_scales, topk_idx, topk_weights, num_tokens_per_rank, is_token_in_rank, num_tokens_per_expert, "
        "symmetric_buffer, recv_x, recv_x_scales, recv_topk_idx, recv_topk_weights, rank_prefix_matrix, "
        "channel_prefix_matrix, recv_channel_prefix_matrix, recv_src_idx, send_head, dispatch_plan, tiling, ffts_addr"
    )
    call = "DispatchUdmaKernelImpl<ascend_deepep::udma::"
    assert (
        f"if (tiling.dispatch_device_trace) {{ {call}DispatchDeviceTrace>( {args}); "
        f"}} else {{ {call}DisabledDispatchDeviceTrace>( {args}); }}"
    ) in compact
    shared_launch = (
        "direct_dispatch_udma_kernel<<<block_dim, ASCEND_DEEPEP_KERNEL_LAUNCH_UB(kDispatchUbBytes), "
        f"stream>>>( {args.replace(', tiling,', ', *td,')});"
    )
    assert shared_launch in compact

    aot = " ".join(preprocess(compiler, preprocess_root, generated, "-DDEEPEP_DISPATCH_AOT=1").split())
    assert "LaunchSharedPayload" not in aot
    assert "direct_dispatch_udma_trace_kernel" not in compact
    wrapper = "direct_dispatch_udma_plan_kernel_do"
    header = " ".join((DIRECT / "common/launch.h").read_text().split())
    parameters = re.search(rf"void {wrapper}\(([^)]*)\);", header).group(1)
    assert f'extern "C" ASCEND_DEEPEP_EXPORT void {wrapper}({parameters})' in aot
    assert f"static void LaunchSharedPayload({parameters})" in compact
    trace_launch = shared_launch.replace("direct_dispatch_udma_kernel", "direct_dispatch_udma_trace_kernel")
    assert f"if (td->dispatch_device_trace) {{ {trace_launch} }} else {{ {shared_launch} }}" in aot


@pytest.mark.parametrize("transport", ["mte", "udma"])
def test_udma_senders_are_runtime_branches_in_the_same_kernel(transport, registry, compiler, tmp_path):
    binary, _ = registry
    generated = subprocess.check_output([str(binary), "source", transport], text=True, timeout=30)
    # Use the actual project headers. Stub only external SDK/system headers.
    for path in [*(DIRECT / "kernels").rglob("*"), *(DIRECT / "common").glob("*.h")]:
        if not path.is_file():
            continue
        for name in re.findall(r'^#include [<"]([^>"]+)[>"]', path.read_text(), re.MULTILINE):
            if not (DIRECT / name).exists():
                stub = tmp_path / name
                stub.parent.mkdir(parents=True, exist_ok=True)
                stub.touch()
    result = preprocess(
        compiler,
        tmp_path,
        generated,
        "-D__CCE_KT_TEST__=1",
        "-DASCEND_DEEPEP_ARCH=3510",
        "-DEP_NUM_TOPK_IDX_BITS=64",
        "-I" + str(DIRECT),
    )
    udma = transport == "udma"
    for symbol in ("DispatchRemoteImpl", "DispatchTokenRemote"):
        assert bool(re.search(rf"void {symbol}\(", result)) is udma
    if udma:
        assert re.search(
            r"if \(tiling.udma_token_schedule\)\s*\{\s*ascend_deepep::udma::DispatchTokenRemote\("
            r"[^}]+\}\s*else\s*\{.*?ascend_deepep::udma::DispatchRemote\(",
            result,
            re.S,
        )
        assert "tiling.udma_token_schedule ? ascend_deepep::udma::TokenWorkers" in result
        assert "td.udma_token_schedule ? TokenWorkers" in result
