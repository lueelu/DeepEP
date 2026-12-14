## 变更说明

- 背景和关联 Issue
- 变更内容和影响范围

## 验证结果

- CPU 测试命令和结果
- 涉及真机的变更请填写机型、EP 规模、测试命令和结果

## 合入检查

- PR 自动运行 `DeepEP / Lint`、`DeepEP / CPU` 和 `DeepEP / CI Contract`。
- 更新提交后，具有仓库写权限的协作者可在本 PR 评论 `/run-npu-ci quick` 或 `/run-npu-ci full`。
- `DeepEP / A5 HT` 汇总环境与打包、Mesh PCIe Dispatch/Combine 和 MegaMoE。设备规模以本次 Actions 报告为准。
- 自动机型识别的 HT 用例通过 `/run-npu-ci auto` 单独触发。
- Runner 部署、触发方式和分支保护见 `docs/ci.md`。
