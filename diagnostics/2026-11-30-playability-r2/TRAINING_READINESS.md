# TRAINING_READINESS — 训练基础设施核查（T21）

状态：**COMPLETED（只读核查 + 工程支线加固；未启动任何真实权重更新）**
证据：`runs/t21_training/training_audit.json`、`training_gate_v2.py`、`runs/t21_training/evidence/`（合成证据文件，仅测试用）

## 1. 继承实现的实际行为

`learning_infra.training_admission(evidence)` 只检查：

- `verified_neural_channel is True`
- `independent is True`
- `matched_controls_passed is True`
- `evidence_sha256` 非空字符串

它**不打开文件、不重新计算哈希、不核对运行版本、不检查 verdict 是否为 PASS、也不要求 turn 通道**。把一份 `evidence_sha256="deadbeef…"`、`verdict="INCONCLUSIVE"`、`files=["/nonexistent"]` 的 stub 传进去，函数**正常返回**（测试记录 `inherited_accepts_stub: true`）。这意味着此前任何“门禁通过”的记录都只可能是调用者自证。

## 2. 加固门禁（工程支线，不改主仓库）

`training_gate_v2.training_admission_v2(evidence, current_version, gate_config_sha256)` 要求每个通道（turn/forward/attack）：

1. 三个布尔均为 True；
2. `verdict == "PASS"`；
3. `run_version` 与当前版本一致；
4. `gate_config_sha256` 一致；
5. 证据文件真实存在，逐文件 SHA-256 与登记一致；
6. 至少一份运行日志 + 一份对照日志。

测试结果：

| 用例 | 结果 |
|---|---|
| 完整合法证据 | ADMITTED |
| 文件缺失 | BLOCKED（missing） |
| 哈希不符 | BLOCKED（hash mismatch） |
| verdict 非 PASS | BLOCKED |
| 版本不一致 | BLOCKED |
| 布尔为 False | BLOCKED |

## 3. 学习规则夹具

`toy_rule()`：配对奖励 +0.003679、零奖励 0、奖励前事件 0、负奖励 −0.003679，符号对称。属于微图夹具，**不是真实内部训练**，也不得被描述为真实训练。

## 4. 结论

- 内部突触学习门禁：**未通过**。原因不是基础设施单点，而是前置的“独立可验证 forward/attack 神经通道”不存在（见 T20）。
- 工程读出训练：允许，但 T16 显示在无方向编码的活动上训练只会过拟合，不改变任务成功率。
- 短程内部学习实验的**代码与门禁已就绪，但不得启动权重更新**；需负责人授权，且必须先有通过 T18/T20 的通道证据。
