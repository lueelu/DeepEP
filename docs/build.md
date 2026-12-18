<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# 构建、打包与安装

wheel 包含 Host 运行时、已编译的 Notify 和 Combine，以及所选模式的 Dispatch。输入和执行约束见 [Elastic 接口](elastic.md)，资源与事件见 [API 指南](api.md)。
MegaMoE 和 EpGmmFused 各有一个可选构建开关。启用 MegaMoE 后，推理与训练一起构建。
包名为 `ascend-deepep`，导入名仍为 `deep_ep`；不要与其他提供 `deep_ep` 的包装在同一环境。

## Dispatch 构建模式

默认预编译 Dispatch（AOT）。在仓库根目录从源码构建时，可设置 `DEEPEP_DISPATCH_JIT`，只接受大写 `ON` 或 `OFF`。

| 设置 | 制作 wheel 时 | 使用 wheel 时 |
| --- | --- | --- |
| 未设置或 `OFF` | Bisheng 把 Mesh HT、LL 编进 `libdeepep_kernels.so`，把 Direct MTE、UDMA 编进 `libdeepep_clos_kernels.so` | 直接启动预编译的 Dispatch，不查 JIT 缓存 |
| `ON` | 打包 Dispatch 设备源码 | DeepJIT 按所选后端准备程序，命中缓存时复用 |

两种模式都沿用自动拓扑选择和跨机检查，也都支持固定地址和动态元数据 SHMEM。
例如选到 Mesh+PCIe 时，两种模式都走 Direct MTE。切换模式需要重新构建、安装并重启作业，
同一 EP 组的所有 rank 请使用同一份 wheel。启动作业时再设置变量不会切换已安装的实现。

完成下文的依赖准备后，通常直接执行安装命令即可。若当前终端曾启用 JIT，先清除设置再构建默认的 AOT 版本。

```bash
unset DEEPEP_DISPATCH_JIT
python -m pip install -v --no-build-isolation --no-deps --force-reinstall .
```

需要 JIT 时改用以下命令。最后一行清除当前终端中的设置，不影响刚安装的包。

```bash
git submodule update --init third-party/deep_jit third-party/fmt
export DEEPEP_DISPATCH_JIT=ON
python -m pip install -v --no-build-isolation --no-deps --force-reinstall .
unset DEEPEP_DISPATCH_JIT
```

在仓库目录外检查实际安装的 wheel。

```bash
python - <<'PY'
import json
from pathlib import Path
import deep_ep

info = Path(deep_ep.__file__).with_name("_build_info.json")
print(json.loads(info.read_text())["dispatch_jit_enabled"])
PY
```

输出 `False` 表示 AOT，`True` 表示 JIT。两种 wheel 使用相同的包名和版本号，分发时请分目录保存。

## 可选动态 SHMEM metadata

固定地址和动态地址模式共用 `dependencies.lock.json` 中锁定的 SHMEM dev 提交，均支持按实例单边释放。
默认使用固定地址。构建动态地址 SDK 时执行以下命令。

```bash
git submodule update --init --recursive
python scripts/build_shmem.py --enable-device-symbol
```

已有 SDK 要切换模式时，停止使用该 SDK 的进程后加 `--rebuild`，然后重新构建并安装
DeepEP wheel。切回固定模式时执行 `python scripts/build_shmem.py --rebuild`。模式参与 SDK 身份和构建缓存，
不能只替换 `libshmem.so`。使用外部动态 SDK 时，先用 `scripts/record_shmem_sdk.py`
登记与锁定提交一致的安装包；动态模式要求同包的 `libshmem_device.a` 和设备头文件。

DeepEP 根据安装头文件自动选择编译方式，不需要额外定义 `ACLSHMEM_DYNAMIC_META`。
动态模式会在首次原生后端使用时、创建 Buffer 前加载两个主要 kernel 库，并保持模块驻留；
普通 `import deep_ep` 仍不加载驱动或设备库。应用中的其他 SHMEM 算子也必须在第一次
SHMEM 初始化前加载，且使用同模式的 SDK 编译。运行时须提供 `aclrtGetSymbolAddress`，
同时满足本仓 CANN/芯片要求。此次接入范围不包含可选 MegaMoE。

### Host 地址占用回归

`tests/clos/source/test_metadata_address.py` 在每个 rank 创建 `ElasticBuffer` 前，
用 Linux `mmap(MAP_FIXED_NOREPLACE)` 精确保留旧 metadata 的 32 MiB 地址区间，
持续到 Buffer 销毁。使用 `PROT_NONE` 只占虚拟地址，不消耗对应物理内存；
不使用普通 NumPy 分配，因为后者不能保证命中目标地址。已有映射不会被覆盖，
注入失败或返回地址不符直接报错。

在已分配的双卡 Linux 环境中，分别构建并安装 **fixed / dynamic 两套完整 SDK 和 wheel**，
每组用新进程运行。四组预期如下：

| SDK / wheel 模式 | 占用旧地址 | 预期 |
| --- | --- | --- |
| fixed | 否 | 初始化、设备 barrier、销毁成功 |
| fixed | 是 | 原生 SHMEM 初始化报错，复现冲突 |
| dynamic | 否 | 初始化、设备 barrier、销毁成功 |
| dynamic | 是 | 初始化、设备 barrier、销毁成功 |

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19091
set -o pipefail

# 安装 fixed SDK/wheel 后，先跑正常对照，再注入地址冲突。
python tests/clos/source/test_metadata_address.py --metadata-mode fixed \
  --expect-init success --output-dir /tmp/meta-fixed-control 2>&1 | tee /tmp/meta-fixed-control.log
python tests/clos/source/test_metadata_address.py --metadata-mode fixed \
  --occupy-old-meta --expect-init failure --output-dir /tmp/meta-fixed-collision 2>&1 | tee /tmp/meta-fixed-collision.log

# 切换为 dynamic SDK，重建并安装 DeepEP wheel 后，在新进程运行。
python tests/clos/source/test_metadata_address.py --metadata-mode dynamic \
  --expect-init success --output-dir /tmp/meta-dynamic-control 2>&1 | tee /tmp/meta-dynamic-control.log
python tests/clos/source/test_metadata_address.py --metadata-mode dynamic \
  --occupy-old-meta --expect-init success --output-dir /tmp/meta-dynamic-collision 2>&1 | tee /tmp/meta-dynamic-collision.log
```

设备和端口需替换为已分配资源；输出目录必须全新。默认 EP2、单机，
`--first-device` 设置进程可见的起始设备号，`--dist-init-method` 设置 HCCL 建组端口，
`--timeout` 为每个 rank 的整体超时（默认 180 秒）。
每个 rank 保存实际 wheel 构建信息、占用地址、执行阶段和结果到 JSON。
负例只接受原生 `aclshmemx_init_attr*` 返回的错误，导入失败、设备崩溃或超时均不算通过；
仍需结合 fixed 正常对照和 SHMEM 原始日志确认是地址冲突，而非其他初始化错误。
此用例验证初始化及设备 barrier，不替代 dispatch/combine 精度回归。

## 前置条件

- Linux、Python ≥3.11、CMake ≥3.20，以及 Make 或 Ninja。构建工具须在 PATH 中。
- 默认 AOT 沿用 C++17。Direct 扩展 `_clos_C` 使用 PyTorch 头文件。如果 PyTorch 在 CMake 中声明了更高标准，
  该扩展会跟随它。例如 PyTorch 要求 C++20 时，AOT 的 `_clos_C` 使用 C++20，Mesh 扩展 `_C` 仍使用 C++17。
  启用 Dispatch JIT 后，这两个 Host 扩展都需要至少 C++20。
- CANN 版本须不低于 9.2.0，并配套匹配的驱动/框架，目标 Ascend950。
  SHMEM 构建脚本和运行时构建均读取 `ASCEND_HOME_PATH/compiler/version.info` 的 `Version`，
  按主、次、补丁版本号比较；`9.2` 按 `9.2.0` 处理，`9.2.0` 和 `9.2.1` 均通过检查。
  允许以 `.`、`+`、`-` 开头的版本后缀，后缀不参与大小比较；完整版本和 timestamp 仍参与构建身份校验。
  通过版本检查不等于该环境已完成编译与设备验证。
- 同一构建 Python 环境安装匹配的 Torch/torch_npu；Clos Host 扩展需要其头文件和库，构建指纹记录框架版本及 C++ ABI。
- 由本仓子模块构建或使用外部固定提交的 SHMEM SDK（见 `dependencies.lock.json`），安装根包含 `include/`、
  `lib/libshmem.so` 以及 `src/device`、`src/device_simt` 等 Device 头文件。
- 普通（HT）dispatch/combine 依赖 SHMEM 的 shared-jetty 支持，包括 Host 配置接口和 Device 共享队列状态；使用锁文件固定的 `cann/shmem` dev 提交，不直接跟随分支最新版本。
- 构建时 CANN 安装中须包含 `tools/bisheng_compiler/bin/bisheng`。使用 Dispatch JIT 时运行节点也需要 Bisheng 和 ld.lld。
- CPU 测试使用 `requirements-dev.txt` 和 PyTorch，安装命令见[测试说明](../tests/README.md#cpu-回归)。wheel 构建依赖固定在 `pyproject.toml`。
- wheel 构建不自动下载/编译外部 SDK。构建时将所选 SHMEM SDK 的运行库打入 wheel；驱动和 CANN 仍由部署环境提供。

## 可选实验组件

MegaMoE 的构建和多机测试入口位于 `experiments/megamoe/scripts/`，
命令、依赖和环境配置见 [MegaMoE 使用说明](../experiments/megamoe/README.md#2-编译安装)。
Ascend950 的 W4A8、W8A8 和 BF16 前反向统一通过 `DEEPEP_BUILD_MEGAMOE=ON` 构建。
使用根仓锁定的 CATLASS/SHMEM、兼容的 PyTorch/torch_npu，并通过 wheel 安装。
BF16 的调用方式见 [MegaMoE BF16 推理与训练](../experiments/megamoe/README.md#bf16前向与训练)。
EpGmmFused 通过 `DEEPEP_BUILD_EP_GMM_FUSED=ON` 构建 AllToAllV → GMM 和 GMM → AllToAllV，
需要单独准备 CatCCOS、其 CATLASS 依赖及 SHMEM SDK，见 [EpGmmFused 使用说明](../experiments/ep_gmm_fused/README.md#构建)。
基础包使用下面的通用构建流程，这些可选组件默认均关闭。

## 分步骤构建（外部 SDK、打包或 CI）

先激活已安装匹配 Torch/torch_npu 的 Python 环境。以下命令在仓库根目录执行，使用仓内固定版本依赖：

```bash
source /path/to/ascend-toolkit/set_env.sh
git submodule update --init --recursive
unset SHMEM_ROOT CATLASS_ROOT  # 使用仓内依赖；外部 SDK 用户见下文。
python scripts/build_shmem.py
export DEEPEP_NPU_ARCH=Ascend950

python -m pip install -r requirements-build.txt
```

主构建默认查找 `third-party/shmem/install/shmem`；MegaMoE 启用时默认查找 `third-party/catlass`。
准备脚本默认要求 SHMEM 源码干净且提交与锁文件一致；已有 build/install 时要求显式 `--rebuild`（会再生成这些构建产物）。
更换 SDK 前停止使用它的作业，之后重建 wheel。完整边界及离线依赖见 [第三方依赖](../third-party/README.md)。

已有外部 SDK 时，加载 CANN 环境、设置 `DEEPEP_NPU_ARCH=Ascend950` 并安装 `requirements-build.txt` 后，可跳过 SHMEM 构建。

```bash
# 仅 Dispatch JIT 或 MegaMoE 需要。
git submodule update --init third-party/deep_jit third-party/fmt
export SHMEM_ROOT=/path/to/pinned/shmem-sdk
# 仅未登记身份的 SDK 运行一次；不能改 manifest 来绕过源码/二进制检查。
python scripts/record_shmem_sdk.py --sdk "$SHMEM_ROOT" \
  --revision "$(python -c 'import json; print(json.load(open("dependencies.lock.json"))["shmem"]["revision"])')"
# 启用 MegaMoE 且不用仓内子模块时，再设置 CATLASS_ROOT=/path/to/pinned/catlass。
```

启用 Dispatch JIT 或 MegaMoE 时，sdist 需携带 DeepJIT 和 fmt 头文件。解包后构建需显式设置 SHMEM_ROOT，以及启用 MegaMoE 时所需的 CATLASS_ROOT。EpGmmFused 的外部源码路径按其构建说明设置。
下方自动化验证入口会将原 checkout 的默认依赖路径固定为绝对路径，确保 sdist 重建使用相同 SDK。

版本声明由 SDK 提供方负责，脚本校验固定公共头文件、记录头文件及库的校验和；不把“头文件一致”等同于“二进制来源可信”。
基础包、MegaMoE（含 URMA）和 EpGmmFused 共用锁文件中的 SHMEM dev 提交。
使用外部 SDK 时必须先登记。缺少 `deepep-sdk.json`、提交不匹配或校验和不一致时，构建会停止。

`setup.py` 元数据查询不需要 SDK/框架。实际构建只经 `build_support.py` 调用根 CMake。
不同工具链、SDK、Python 环境和构建模式使用不同指纹目录；源码哈希仅用于标识产物，
修改 Python、测试或单个 kernel 不切换整个构建目录。`DEEPEP_BUILD_MEGAMOE` 默认 OFF；
ON 的构建与使用方式见 [MegaMoE 文档](../experiments/megamoe/README.md)。
安装产物没有构建机绝对 RPATH。`deep_ep/.libs/` 携带 `libshmem.so`、`libshmem_utils.so`、
`aclshmem_bootstrap_config_store.so` 和 `aclshmem_bootstrap_uid.so`，哈希记录在 `_build_info.json` 中。
启用 Dispatch JIT 或 MegaMoE 时，wheel 还包含 `deep_ep/_kernel_src/shmem/` 中的 SDK 头文件，动态模式下另含 `deep_ep/.libs/libshmem_device.a`。
V1/V2 首次加载原生扩展时先校验并加载包内 SHMEM 运行库。Dispatch JIT 初始化时另行核对 SDK 头文件和动态模式所需的设备归档。
安装后只需加载匹配的 CANN 环境，不需要设置 `SHMEM_ROOT` 或向 `LD_LIBRARY_PATH` 添加 SHMEM 路径。
`SHMEM_ROOT` 仅用于构建时选择 SDK，不能覆盖已安装 wheel 的运行库。
缺库或哈希不符会要求重新安装，不回退到外部 SDK；若进程已加载另一套 SHMEM，则报冲突并要求重启干净进程。
同一进程内其他 SHMEM 使用者也必须遵守该单一运行库约束。

启用 Dispatch JIT 后，固定地址模式下 Direct 在构造 Buffer 时准备所选入口，Mesh 在首次使用 HT 或 LL 时准备相应入口。
动态模式需要在 SHMEM 初始化前注册设备模块，构造 Buffer 时可能已触发编译。
编译环境和设备源码不变时，Mesh HT 在支持的 EP 规模间复用同一程序，Direct UDMA 的 peer 和 token 调度也共用一份程序。
DeepJIT 默认将编译产物缓存在 `$HOME/.dj`。可在启动作业前用 `DJ_JIT_CACHE_DIR` 统一指定目录，
或分别使用 `EP_JIT_CACHE_DIR`（Mesh）和 `EP_DIRECT_JIT_CACHE_DIR`（Direct）覆盖该设置。
同一用户的多个进程共享支持文件锁的缓存目录时，同一键只由一个进程编译。其他进程等待后复查产物。
使用 JIT 版做设备验证时，可给 `python -m scripts.jit.validate_dispatch` 加 `--timing --shared-cache`。首次使用空的
`--cache-root`，随后用新进程复用该目录并更换 `--output`。每个 rank 的结果中，`initial_compile_ms`
记录该程序在本进程首次准备时的后端编译耗时，直接命中或等待其他进程发布时为 0，后续复用仍保留首次值。
`warm_prepare_us` 是进程内连续 100 次准备的均值。`buffer_ms` 是构造耗时，`dispatch_ms` 依次记录
新建路由和可选的复用路由，分别给出到设备完成的墙钟时间和 payload 的设备事件时间。计时会引入同步。


## 编译与安装

Host 编译器优先使用 `CXX` 指定的可执行文件；未设置时依次查找 PATH 中的
`c++`、`g++`、`clang++`、`bisheng++`、`bisheng`，再查找 CANN 的
`tools/bisheng_compiler/bin`。自动探测会跳过无法执行 `--version` 的候选；
显式指定的 `CXX` 无效则报错。保留 `c++ -> ccache` 等符号链接的调用名称，
不要把 `CXX` 设成裸 `ccache`。编译器是否满足所选模式的 C++ 标准和链接要求仍由 CMake/实际构建验证。
日志会输出选中的 Host 编译器路径，Device kernel 继续使用 CANN Bisheng。

单机编译并安装仍使用：

```bash
python -m pip install -v --force-reinstall --no-build-isolation --no-deps .
```

这条命令会编译 Host 和 Device、生成 wheel 并安装到当前 Python 环境。
在本地源码目录构建时，还会自动为 `deep_ep/` 准备原生扩展、设备库、SHMEM 运行库目录和构建信息的软链接，
无需额外执行开发安装命令，也不修改 `PYTHONPATH`。从仓库根目录启动、或 `PYTHONPATH` 含仓库路径/空项时，
源码包可以加载同一次构建的完整产物。软链接经 `.native-build` 指向 `build/source-native/` 中的独立副本，
全部产物准备完成后切换；不会借用其他安装包的扩展，也不会覆盖手工放置的普通文件或非本流程管理的链接。
该副本不依赖 pip 临时目录；删除 `build/` 会使源码链接失效，重新执行构建安装命令可恢复。
wheel 中仍是独立的真实文件，安装版不依赖源码目录；仅安装已有 wheel 不会修改其他源码 checkout。
同一个 checkout 的源码链接对应最后一次成功构建的 Python/SDK 环境，不要在运行源码作业期间重建或切换环境。
`requirements-build.txt` 只安装构建依赖，不能替代上述命令；修改 kernel 或 Python 包代码后重新执行上述命令。
只改 `tests/` 或文档时，更新共享源码即可，无需重新编译安装。

多机共享目录只需在一台机器生成 wheel，再在各节点的 Python 环境安装同一个文件：

```bash
python -m pip wheel -v --no-build-isolation --no-deps . -w /path/to/shared/wheels
python -m pip install --force-reinstall --no-deps /path/to/shared/wheels/实际文件名.whl
```

`pip wheel` 只编译打包，不安装。第一条仅执行一次，第二条在每个独立 Python 环境执行；
使用本次生成的实际文件名，不要硬编码旧版本，也不要在多台机器同时编译同一共享 checkout。
每台运行节点都需要加载匹配的 CANN 环境并设置运行时共享 endpoint；SHMEM 使用同一 wheel 内附的运行库，详见
[单机/多机测试](../tests/README.md)。

若需要同时交付源码包与 wheel，可在安装构建依赖后执行
`python -m build --sdist --wheel --no-isolation`，产物位于 `dist/`；该命令同样不会安装。

以下选项同时作用于 Host 和 Device；默认 Release、4 个编译任务：

```bash
export CMAKE_BUILD_PARALLEL_LEVEL=8
export DEEPEP_BUILD_TYPE=RelWithDebInfo  # Release / RelWithDebInfo / Debug
```

排查 Global Clos dispatch 或 UDMA 发送异常时，可在构建前执行
`export DEEPEP_CLOS_DEBUG=ON`，然后重新构建并安装。此开关独立于
`DEEPEP_BUILD_TYPE`，可在 Release 下开启。开启后，设备端会额外检查
metadata 打包窗口的 token 范围和顺序、channel 前缀与发送计数、本卡复制索引、
SIMT 元数据写入范围及 scale 的 channel 跨度，并在相关 trap 前打印定位信息。
同一 SIMT warp 中同时触发同一检查的线程只打印一次。
默认值为 `OFF`，跳过上述额外检查。请保持路由、前缀及缓存 plan 一致，
不要修改 handle 内部张量。WQE 源和目标、接收输出容量、scale 前缀和 token
范围等基础检查及通信超时日志在两种构建下均保留。
可通过 `_build_info.json` 的 `clos_debug` 字段核实实际构建选项。

支持 Ninja、Unix Makefiles 等单配置生成器。不同构建模式保留各自的缓存。
并行度改变不会切换缓存；内外层并行任务可能重叠，内存不足时降低并行度。
增量复用要求保留同一 checkout 的 `build/`；从新的源码包目录构建会使用新的缓存。

工程分工：

- `build_support.py`：环境校验、工具链缓存、调用 CMake、写入 `_build_info.json`。
- 根 `CMakeLists.txt`：Host 封装、Python 扩展 `_C.so`、能力声明、链接及安装。
- `cmake/Device.cmake`：每次进入独立 Device 构建，由子工程判断是否需要重新编译。
- `cmake/device/CMakeLists.txt`：Bisheng 源文件列表及编译选项，生成 `libdeepep_kernels.so`。
- `cmake/Dependencies.cmake`：Host/Device 共用的 CANN 和 SHMEM 库定位。

新增算子涉及的源码注册和检查项见[开发指南](development.md)。
编译器依赖信息负责追踪公共头文件；无改动、仅改 Python/测试时，不重新编译原生目标。
修改一个 kernel 时仅编译受影响的对象并重新链接，修改公共头文件时重编依赖它的对象。

wheel 中 `_C.so` 和 `libdeepep_kernels.so` 放在同一目录，通过 `$ORIGIN` 查找。
安装阶段会清除 setuptools 构建目录里遗留的旧 `libdeepep_notify.so`；包校验拒绝混入旧库。
CPU 构建预检和打包回归位于 `tests/runtime/test_build.py`，检查配置、缓存键、构建命令与产物要求；
这些测试不执行真实 Bisheng 编译，也不替代 Device 增量构建和设备验收。

## 自动化构建、隔离安装与验证

在已准备好匹配 torch/torch_npu、pytest 与构建依赖的环境中运行：

```bash
python scripts/validate_package.py --output /path/to/new-validation-directory \
  --system-site-packages
```

该命令创建新 venv，在其中自动安装固定的构建/测试依赖，运行源码测试，构建 wheel/sdist、从 sdist 再构建 wheel、检查内容与元数据，安装后在源码目录外运行测试。
无网络环境使用 `--wheelhouse /path/to/wheels`，只从预下载目录安装；缺包明确失败。
`--system-site-packages` **明确复用已有框架依赖**；不是宣称完全隔离所有 Python 依赖。
省略此选项创建不继承系统包的环境，需要另行准备框架/测试依赖，否则验证失败。
不会修改调用方 Python 环境，也不会默认占用设备。输出目录必须全新；失败日志/产物保留用于定位。

设备资源已由作业调度方分配后，可追加真实运行时验证：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1
export DEEPEP_SHMEM_ENDPOINT=tcp://127.0.0.1:19091
python scripts/validate_package.py --output /path/to/another-new-directory \
  --system-site-packages --runtime-ranks 2
```

设备编号和端口为示例，必须替换为本作业已预留资源。不要复用已有任务的通信端口。
支持显式选择 EP2/4/8 的资源测试；结果仅覆盖实际执行的规模。
每个 rank 的成功结果、JUnit XML 和 `validation.json` 一并保留；失败不会写成功摘要。

`--runtime-ranks` 只验证资源、事件与生命周期，不是 dispatch/combine 正确性或带宽。安装后分别运行 HT dispatch、HT combine 和 LL 系统测试，命令集中在[测试入口](../tests/README.md)。普通 pytest 和默认构建安装检查不自动执行设备 ST。

`--ep-roundtrip npu-stub` 可在构建安装后追加双卡 NPU Tensor/HCCL 参考闭环；使用同一组两张已分配设备。该入口不是 DeepEP 原生通信验收。`--ep-roundtrip native` 要求 V1 Buffer 通信方法，不能用于当前 V2 算子，详细边界见[参考闭环说明](../tests/README.md#cpu-与-npu-参考闭环)。

## CI 与产物

按变更范围运行 pre-commit、CPU API、参考、运行时和构建预检，并在匹配环境中执行设备检查。CPU fault-injection 使用 Linux/g++；CANN ABI 和 NPU 测试在目标环境单独执行。检查命令见[开发指南](development.md#提交前检查与-ci)，Runner 和触发配置见 [CI 部署与门禁](ci.md)。

在具备 CANN、SHMEM、框架与已分配 NPU 的环境执行本页验证命令。保留 `source-tests.xml`、`installed-tests.xml`、`validation.json` 和逐 rank 输出，wheel/sdist 作为独立产物归档。安装成功、CPU 通过和设备算子通过分别记录，不互相替代。
