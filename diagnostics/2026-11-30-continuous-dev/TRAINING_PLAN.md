# 内部学习与训练基础设施

**VERIFIED（基础设施）**。提供 ViZDoom RGB reset/step、无窗口评价器、每步事件与动作 CSV、轨迹与成功评估、episode 截断、固定种子划分、资源安全停止。策略签名只接收 RGB 与自身控制时钟；内部状态/相对角误差只进入 evaluator 和奖励。转向奖励是角误差收敛、微小动作成本和稳定成功项。固定窗分别标明终止、超时与成功。实际游戏 rollout 全程冻结参数。

独立 checkpoint 记录锁定图和配置 SHA、初值、当前数组、差分与 changed count。小夹具验证奖励方向与 checkpoint 内容，真实权重更新次数为 **0**。内部更新 gate 要求 forward/attack 各有真实神经信号、匹配控制与通道独立性证据。在无证据和仅有 forward 合格证据时分别拒绝。数值 toy rule 仅以单条突触资格迹验证正刺激、零奖励、提前奖励和负奖励的更新符号。没有从这一微图结果推论实际奖励学习性能。

**NOT_RUN（内部学习）**。先锁定两个动作在非注入模式下的单独通道验收，明确黑屏、读出乱序、恒定动作和动作重放的差异。门槛通过后才预注册局部权重扰动及少量有功能证据的连接。逐一比较无学习、真实奖励、随机奖励、空奖励与冻结对照，预算及 seed 配对。记录参数变化、任务方向、退化、饱和和奖励代理漏洞。测试种子与开发/验证分离，锁定更新规则后才打开。训练／验证评价输出按 checkpoint 连接即可构建学习曲线；本轮只有冻结 rollout 曲线。长训需事先授权。

[框架源码](learning_infra.py) · [独立夹具与种子](training_fixture/training_smoke.json) · [冻结 checkpoint 样例](training_fixture/checkpoint/checkpoint.json)
