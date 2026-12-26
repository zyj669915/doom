# R17 正式连接层修复与 R16 重验

目标：不训练游戏、不修改神经连接拓扑、权重和动力学，只消除 R16 已定位的接口/验收错误，再区分神经信号与接口故障。

## 已改生产代码

- `../2026-12-07-fly-brain-live/named.py`：生物对照（DNa02 / DNp09 / MDN / MN9）和 BCI（DNp20 / DNpe017）分别定义；使用实际图的 body ID 解析。先作左右原始差值，再用共同方向标尺及最终限幅；移动单独标尺，游戏开火单独阈值及跨越事件。连续状态不是脉冲或实测放电。
- `named_runtime.py`：UI 与新验收共用一套神经→动作入口，强制真实有效性掩码及统一 96/255 基线、5 子步，校验标定文件与图哈希。默认模式不读取旧训练 VNC 权重；允许用户明确选择历史训练对照。旧显示归一化动作接口已禁用。
- `brain_live.py` / `viz.py` / `showcase.py`：真实生产调用使用新解码器与掩码，显示与实际执行区分。
- `../2026-12-06-doom-vision-r14/arena.py`：统一 `turn>0` 为左转；前后退有符号；细微角度积累、零命令清空残余；显式启用静态游戏测试内的 ATTACK 按钮，不将其伪装成天然攻击功能。保持非战斗地图。
- `colour_controller.py`：默认视觉基线与所有正常入口一致（96/255）。

## 重验结果

| 项 | 状态 | 证据 |
|---|---|---|
| T00/T03 实际 named-only 与掩码位不变 | PASS | runtime_audit.json：禁读历史训练权重，两种模式都能执行真实图；未观测柱白/黑结果逐位相同 |
| T01 具名细胞身份 | PASS | r16_rechecks/T01.json |
| T02 6,197,663 边独立重构 | PASS | r16_rechecks/T02.json |
| T04 动力学数值及因果 | PASS | r16_rechecks/T04.json |
| T05/T07 接口回归与新量程 | PASS（离线） | 6 项 R17 + 7 项 R14 单元测试；calibration_report.json 中两模式转向最终饱和率均 8.3%，不再双侧剪切 |
| T08 修复时间混叠、生产方向输出 | FAIL | okr_report.json（8 相位）；okr_production_report.json（12 相位，实际解码器）。四组速度方向信号仍偏同一侧 |
| T06/T09/T10 修复后的真实引擎 | BLOCKED | actual_recheck/report.json；该次初始化返回 IPC 拒绝访问，原因未确定，不代表其他运行环境能力；尚未验证实际后退、小转向和开火事件，也未证明闭环 |

T08 旧版 0.2 s 时间步、30 度周期、120 deg/s 的 24 度帧差与反向 6 度等价；新版用 0.05 s、最大 6 度帧差并验证各序列均不相同。分别记录原始差值、固定静态组差值、实际命令及 T4/T5/VP/DN 群体响应；不把基线差值当成真实动作。T10 新版使用目标存在的镜像刺激作为正条件，并为每个控制臂独立新建 Arena，不用无目标场景强求运动。遮蔽、断边、禁动作、冻结输入分别隔离，实际提交动作和原始命令分别记录。

注意：旧 R16 的验收归档未被改写，旧 T05/T07/T09 的 PASS 不代表新生产路径，通过上述替代实验复核。T11/T12 大规模实机实验未重新运行。接下来需检查 T4/T5 各亚型的方向选择性及 VP→DN 传播，不能把当前数学求解通过等同于有生理功能。内部图、gain=.9、alpha=.75、min_contacts=5 均未调整。

## 执行命令

```powershell
$py='D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$r17='D:\doom\code\rounds\2026-12-07-r17-interface-repair'
$live='D:\doom\code\rounds\2026-12-07-fly-brain-live'
& $py -B "$r17/test_interface.py"
& $py -B "$r17/okr.py" --output "$r17/okr_repeat.json" --phases 30 --steps 60
& $py -B "$r17/closed_loop.py" --output "$r17/actual_repeat" --steps 20
& $py -B "$live/brain_live.py" --drive named --mode biological
& $py -B "$live/brain_live.py" --drive named --mode bci
```

`closed_loop.py` 必须在之前能成功运行 R15 Doom 的环境执行，失败时生成显式 BLOCKED_OR_FAILED 报告。R18 增加独占锁、进程只读预检和异常清理，见 `R18_DIRECTION.md`。标定文件是 `../2026-12-07-fly-brain-live/data/named_calibration_v2.json`，基于固定刺激集而非行为标签，未经游戏训练；旧 `named_scale.npz` 保留历史用途。
