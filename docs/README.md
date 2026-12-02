<!--
Copyright (c) 2026, Lu Lu
Modified by Joyce_An 2026
-->

# 文档导航

项目概览见[中文首页](../README.md)或 [English README](../readme_en.md)。

| 硬件或部署 | 后端与接口 | 测试与性能 |
| --- | --- | --- |
| Atlas 950 SuperPoD（华为云 A5 1D PoD） | [Mesh+Clos 后端](machine_backends.md#atlas-950-superpod华为云-a5-1d-pod) · [V2 HT/LL 接口](elastic.md) | [设备测试](../tests/README.md#atlas-950-superpod华为云-a5-1d-pod) · [HT](performance.md#ht-kernel-耗时) · [LL](performance.md#ll-kernel-耗时) |
| 灵衢全 Clos 组网 | [Direct UDMA 后端](machine_backends.md#灵衢全-clos-组网) · [V1 入口](machine_backends.md#全-clos-v1-入口) · [V2 示例](../README.md#灵衢全-clos-组网) | [公开 API 精度与带宽测试](../tests/README.md#灵衢全-clos-组网) · [带宽口径](performance.md#全-clos-带宽测试) |
| Atlas 350 加速卡 | [Direct MTE 后端](machine_backends.md#atlas-350-加速卡) · [EP4 示例](../README.md#atlas-350-加速卡) | [机型、同机与映射检查](../tests/README.md#atlas-350-加速卡) |

## 通用文档

| 阅读任务 | 文档 |
| --- | --- |
| 配置环境、构建和安装 wheel | [构建指南](build.md) |
| 创建 Buffer、管理事件与资源、了解上游兼容范围 | [API 指南](api.md) |
| 核对自动识别、显式选择和拓扑文件回退条件 | [机型探测](machine_backends.md#运行前检查机型) · [后端选择](machine_backends.md#选择后端) |
| 使用 AllToAllV → GMM 和 GMM → AllToAllV 融合算子 | [EpGmmFused](../experiments/ep_gmm_fused/README.md) |
| 了解 MegaMoE 融合计算流程 | [MegaMoE](../experiments/megamoe/README.md) |
| 使用 MegaMoE BF16 进行推理或训练 | [BF16 接口与用法](../experiments/megamoe/README.md#bf16-接口) |
| 定位 Python、Host、Device 调用链 | [架构说明](architecture.md) |
| 运行 CPU 检查和 NPU 系统测试 | [通用回归与参考](../tests/README.md#通用回归与参考) |
| 理解各测试的精度判据和 Golden | [精度说明](precision.md) |
| 测量 kernel 耗时、解释统计和带宽 | [性能说明](performance.md) |
| 规划 benchmark 负载、读取通用结果格式 | [benchmark 工具](../benchmarks/README.md)、[结果格式](../benchmarks/results/README.md) |
| 修改代码、运行格式检查和 CI | [贡献指南](../CONTRIBUTING.md)、[开发指南](development.md) |
| 查阅依赖版本、参考来源和第三方许可 | [第三方说明](../third-party/README.md) |
