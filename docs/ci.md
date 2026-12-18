# DeepEP CI 部署与门禁

本流水线参考 flash-linear-attention-npu 的评论触发、可信 CI 定义、独立设备执行及结果汇总方式。
设备阶段运行单机 mesh_pcie V2 Dispatch/Combine 和 MegaMoE W4A8 精度检查，也保留单独触发的自动机型 HT 用例。

## 自动 CPU 检查

每次 PR、main push 和手动触发在 GitHub-hosted runner 上执行以下检查。

- `DeepEP / Lint`：固定版本的 pre-commit 全仓检查。
- `DeepEP / CPU`：Python 3.11、g++、CPU 版 PyTorch 2.12.0 和非 framework pytest。
- `DeepEP / CI Contract`：独立检查 Python 测试矩阵和报告契约、Node 状态回传逻辑、Bash 语法和工作流配置。

CPU 版 PyTorch 用于运行 CPU tensor 和 runtime mock 测试。NPU package 阶段使用匹配的 Torch/torch_npu
执行安装后的框架检查，设备精度与通信由后续设备检查验证。

## 单机 NPU runner 的准备

在仓库 Settings → Actions → Runners 注册或编辑标签。PR 的 `quick`、`full` 和 Daily 作业都要求
`self-hosted`、`linux`、`ascend950`、`deepep-ci` 四个标签，测试环境需支持 Direct MTE 和 MegaMoE。
PR 的 `auto` 作业额外要求 `deepep-auto-ht`，由能自动识别为 `mesh_clos` 的 A5 HT 环境接收。
各台机器使用各自服务账号下的 `~/deepep-ci/runner.env`。

在 runner 服务使用的 Python 环境准备：

- Python 3.11、配套 Torch/torch_npu、CANN 9.2.0 和驱动、URMA 及 SHMEM 所需运行时；
- g++（C++17）、CMake、Make/Ninja、Bisheng、Git、flock；
- `requirements-build.txt` 和 `requirements-dev.txt` 中固定版本依赖；
- 可访问 `.gitmodules` 中的 SHMEM、CATLASS 源码仓和 SHMEM 构建所需的依赖源；CANN 安装需包含 MegaMoE 用到的 Tensor API 头文件。

作业使用预装的 CANN 和 Python 环境。取得机器锁后，从可信 CI 检出的源码初始化 SHMEM 子模块，
调用 `scripts/build_shmem.py --rebuild` 构建锁定提交并生成 `deepep-sdk.json`。
作业将校验通过的 SDK 放到 `SHMEM_ROOT`。quick 和 full 从可信 checkout 初始化固定版本的 CATLASS 头文件，
并用启用 MegaMoE 的同一个 wheel 跑三个设备检查。auto 使用基础 wheel。设备 timer 和 EpGmmFused 均关闭。
离线环境可配置完整 wheelhouse，包含构建、测试依赖及传递依赖。

升级 SHMEM 的 PR 需要先由 runner 维护者在独立、已审核的 checkout 按新锁文件构建 SDK，并将含
`deepep-sdk.json` 的安装目录放到 `$HOME/deepep-ci/shmem-sdks/<SHMEM 完整提交号>`。
仅当 PR 与默认分支的 SHMEM 子模块提交不同时，CI 才使用该目录，不覆盖默认 SDK。
CI 核对子模块提交、锁文件、SDK 清单和 wheel 构建记录，并在加载前检查头文件和库的哈希。
缺少对应 SDK 时环境检查失败。工作流执行默认分支的 CI 脚本，首次启用这套流程须先将 CI 改动合入默认分支。

由 runner 维护者在服务账号下执行 `install -d -m 0700 "$HOME/deepep-ci"`，
然后编辑 `~/deepep-ci/runner.env`。例如账号为 `zzh` 时，配置文件为 `/home/zzh/deepep-ci/runner.env`。
下方示例将 Python 环境、SHMEM SDK、共享锁和可选 wheelhouse 放在同一目录。CANN 使用主机已安装的环境。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# 由 CI 构建并更新此目录，提供给 wheel 编译及加载使用。
export SHMEM_ROOT="$HOME/deepep-ci/shmem-sdk"

# 示例使用 runner 账号管理的 deepep-ci Conda 环境。
export DEEPEP_CI_PYTHON="$HOME/deepep-ci/conda/envs/deepep-ci/bin/python"
# 配置 EP 规模。quick/full 的 EP2 作业从 Runner 可见的所有卡中自动选择。
export DEEPEP_CI_DEVICES=0,1
export DEEPEP_CI_MASTER_PORT=19090
export DEEPEP_CI_SHMEM_PORT=19091
# 所有本机 DeepEP runner 共用 runner 可写的同一个锁文件。
export DEEPEP_CI_LOCK="$HOME/deepep-ci/machine.lock"
# 可选；配置后 package 验证仅从该目录安装依赖。
# export DEEPEP_CI_WHEELHOUSE="$HOME/deepep-ci/wheelhouse"
```

机器锁覆盖 SHMEM 构建、SDK 更新和后续设备验证。设备数从 `DEEPEP_CI_DEVICES` 推导，支持 EP2/4/8。
quick 和 full 的 EP2 作业在打包检查完成后，通过 `npu-smi` 扫描 Runner 可见的所有 NPU。
只选处于同一 CPU Affinity 且状态为 `OK` 或 `WARNING` 的卡。优先选两张空闲卡，卡对中 `OK` 的卡越多越优先。
如果允许使用忙卡也凑不出符合条件的卡对，作业在选卡阶段立即失败。
如果有卡对但还不能凑齐两张空闲卡，最多等待 5 分钟，每 15 秒重新查询。超时会告警提示可能有并行任务占卡，
按 `OK` 卡数、空闲卡数、温度的顺序选择卡对继续。
同一次作业的设备测试共用选中的卡对，报告记录实际设备 ID 和 EP 规模。
每个设备用例失败后最多重试 3 次。每次尝试分别写日志，报告只使用该次尝试生成的结果。重试用尽后作业在该用例失败并退出。
EP4/8 和自动机型检查（auto）使用固定卡列表。端口也需预留给 CI，文件锁只约束遵守该锁的进程。
同一 required context 允许这三种规模，必须由管理员维护固定覆盖策略；若要求 EP8，固定预留八卡并保护此配置。

自托管 runner 会以服务账号执行待检 PR 代码，该账号也能修改家目录里的配置。
使用专用账号和可重置的测试节点，隔离生产网络、凭据和私有源码。
有组织 runner group 时，将其限制到默认分支上的 `.github/workflows/npu-ci.yml`。
接收 Nightly CI 作业的 runner group 也需要允许默认分支上的 `.github/workflows/Nightly-CI-v1.0.0_dev-pipeline_deepep.yml`。
公共仓库的设备节点应采用每作业重置的环境，并在部署时验证只有预期的工作流可以访问 runner。
写状态的 prepare/finalize 在 GitHub-hosted runner 上执行，设备 job 只授予 contents read，checkout 不保留 Git 凭据。
作业脚本回收超时、取消或异常退出的子进程。宿主机故障或强制杀死 runner 后，复用设备前检查残留进程。

## 触发方式及执行范围

workflow 合入默认分支后，具有仓库写权限的协作者可在 PR 评论：

```text
/run-npu-ci quick
/run-npu-ci full
/run-npu-ci auto
```

仓库 Admin 也可以从 Actions 的 `DeepEP Single-host NPU CI` 手动填写 PR 编号和模式。
评论触发要求 Write 或更高仓库权限。工作流使用默认分支的 CI 定义，接受指向默认分支的非草稿、未关闭 PR。
触发前，把当前默认分支合入 PR 分支或将 PR 分支变基到当前默认分支。
评论 workflow 需要存在于默认分支才会接收 issue_comment 事件。

### DeepEP Nightly CI

具有仓库 Write 或更高权限的协作者可以在 **Actions → DeepEP Nightly CI → Run workflow** 选择默认分支 `main`，
`ci_mode` 选 `quick` 或 `full`。这是无需 PR 的手动工作流。
作业检出触发时的默认分支提交，使用与 PR 的 `quick`、`full` 相同的 runner 标签，运行环境、打包、Dispatch、Combine 和 MegaMoE 检查。
结果见 Actions Summary 和归档产物。

### quick 和 full

| 阶段 | 内容 |
| --- | --- |
| environment | 固定 SHMEM SDK 的版本、头文件和库校验和检查 |
| package | `validate_package.py` 的源码测试、wheel/sdist、sdist 重建、隔离安装和安装后回归 |
| dispatch | 独立 torchrun 作业校验 peer payload、本地专家索引、权重与 FP8 scales |
| combine | 独立 torchrun 作业先 Dispatch，再校验专家输出回传及权重 |
| megamoe | 生成 CPU Golden，再执行 W4A8 公开接口的精度与专家计数校验 |

两个检查使用 `ci/run_mesh_pcie.py`，通过公开 V2 接口为整个同机 HCCL EP 组指定 `machine_type="mesh_pcie"`。
后端使用 Direct MTE，初始化时必须通过 peer 内存映射检查。两组都以非展开布局执行，覆盖 BF16/FP8 Dispatch 与有权重/无权重组合。
quick 使用每 rank 32 个 token，full 使用 257，固定 H7168/K6/E256。
Dispatch、Combine 与 MegaMoE 分别启动新进程。设备检查失败后仍执行其他检查，环境或打包失败时结束设备 job。
报告记录实际 EP 规模、dtype/权重检查数、测试项与 token 数。
单机 mesh_pcie 用例覆盖本文列出的路径，A5 HT、LL 和跨机通信仍有各自的测试入口。

MegaMoE 在 quick 和 full 中均运行仓内 `smoke` 配置，使用 BF16 输入、每 rank 32 个 token、
H1024、I256、8 个路由专家、top-k 2。测试对照 CPU Golden 检查全部 token、专家计数和重复调用的计数累加。

需要单独验证资源和事件生命周期时，可手动为 `scripts/validate_package.py` 指定 `--runtime-ranks`。
设备脚本从可信 CI checkout 启动，加载隔离环境里的已安装 wheel，工作目录在源码树之外。
每个命令有超时，Linux subreaper 及进程组清理回收本作业的子进程。

### 独立的自动机型检查

`/run-npu-ci auto` 执行原来的 `tests/elastic/test_dispatch.py` 和 `tests/elastic/test_combine.py`，
通过 `ElasticBuffer` 自动识别后端。所有用例使用每 rank 32 个 token，固定 H7168/K6/E256，
保留所有路由、BF16/FP8 和原来的权重组合。EP8 额外测试 rank 去重。
此模式使用原有的 HT 工作区配置，任一阶段失败时结束本次 auto 运行。
auto 使用独立的 `DeepEP / Auto HT`、`DeepEP / Auto / Environment and Package`、
`DeepEP / Auto / Dispatch` 和 `DeepEP / Auto / Combine` 状态。触发 auto 模式时才创建这些状态。
在配置为 `mesh_pcie` 的节点验证 V2 Direct 时使用 quick 或 full；原 HT 用例需要适配 HT 的机型和拓扑。

## 状态和产物

默认分支上的 PR 就绪、新建、更新、重开或修改时，元数据 workflow 为当前 head SHA 补写缺少的 pending 状态。
它使用默认分支的状态脚本。prepare 复核请求者的权限并固定 head/base/CI SHA，设备 job 检出精确 head 并验证它包含该 base。
同一 PR 的 quick 和 full 共用一个并发组，auto 使用单独的并发组。本机设备任务通过共享机器锁串行占用资源。

| PR 检查名 | 内容 |
| --- | --- |
| `DeepEP / NPU / Environment and Package` | 环境、wheel/sdist 构建、隔离安装和安装后回归 |
| `DeepEP / Mesh PCIe / Dispatch` | 本次 EP 规模要求的 Dispatch 用例 |
| `DeepEP / Mesh PCIe / Combine` | 本次 EP 规模要求的 Combine 用例 |
| `DeepEP / MegaMoE` | 单机 W4A8 精度及专家计数 |
| `DeepEP / A5 HT` | 保留分支保护中已配置的总门禁名称，校验本次单机 NPU 运行 |

Dispatch、Combine 和 MegaMoE 按各自的执行和归档证据独立发布状态。Actions Summary 同时显示各项结果。

finalize 在 GitHub-hosted runner 上使用可信脚本，仅在以下条件都满足时发布总门禁成功：

- 设备 job 和 artifact 下载都成功；
- 所有预期阶段成功、顺序正确，汇总任务独立读取并复核逐 rank 报告、检查数、源码身份、后端、实际 token 数及 MegaMoE Golden 结果；
- head/base/CI SHA、run ID、attempt、模式及 PR 编号一致；
- 归档 wheel 的实际 SHA256 与执行报告、package validation 一致；
- 发布前 PR head 和目标分支 commit 均未变化。

旧作业不会给新 commit 写成功。作业中 base 更新会使本次验证失败，更新 PR 后重新触发。
上传 result、逐阶段日志、package validation、JUnit XML、wheel/sdist 和 所选模式的逐 rank JSON，保留七天。
setup、checkout 或硬取消可能没有 result，这时最终门禁保持 pending 或发布 failure，绝不能放行。
日志含机器路径和测试信息，请按仓库可见性管理 artifact。定期维护 runner 工作区和临时产物的磁盘空间。

## GitHub 分支保护

1. 通过引导 PR 将 workflow 合入默认分支，确认 `DeepEP / Lint`、`DeepEP / CPU`、`DeepEP / CI Contract` 成功运行。
2. 在目标仓库 **Settings → Rulesets** 创建启用的默认分支规则，勾选 **Require a pull request before merging** 和
   **Require status checks to pass**，将上述三个自动检查设为必过。review 数量、Code Owners 和 bypass 按团队权限配置。
3. 配置单机 NPU runner 后，用最新默认分支上的测试 PR 发送 `/run-npu-ci quick`，确认四个分项、总门禁和归档产物完整。
   将 `DeepEP / A5 HT` 加入必过项，并启用 **Require branches to be up to date before merging**。
4. 在测试 PR 推送新提交，确认 NPU 状态回到 pending 且 GitHub 阻止合入。重新触发后检查通过，再验证合入放行。

按 GitHub 展示的实际状态名称配置必过项。设备分项可在 PR 和 Actions Summary 查看，总门禁校验整次单机 NPU 运行。
本版没有 merge_group 触发，不接入 GitHub merge queue；需要 merge queue 时另行实现合并队列提交验证。

## 后续扩展

LL 要求 EP16+，独立接入多机调度后设置单独的 required context；不能用本单机 mesh_pcie 状态替代。
EpGmmFused 使用独立的构建开关、依赖和设备精度矩阵。
性能先收集可重复基线，后续独立设置回归阈值，不把当前的正确性 quick/full 当作性能门禁。

参考：[GitHub runner 部署](https://docs.github.com/en/actions/how-tos/manage-runners/self-hosted-runners/add-runners)、
[安全边界](https://docs.github.com/en/actions/reference/security/secure-use)、
[分支保护](https://docs.github.com/en/repositories/configuring-branches-and-merges-in-your-repository/managing-protected-branches/about-protected-branches)。
