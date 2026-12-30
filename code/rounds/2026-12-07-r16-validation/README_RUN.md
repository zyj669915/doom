# DoomFly R16 — 连接层验收 复现说明（README_RUN）

> R16 是历史验收归档。R17 已修复正式运行接口及 T08/T10 的实验设计；当前功能重验请使用 `../2026-12-07-r17-interface-repair/README.md`，不要把下方旧参考解码的 PASS 当作新正式程序结果。原始 R16 数据与 zip 保留。

## 1. 这是验收，不是训练
本轮目标：验证**未经过游戏学习的虚拟果蝇**的连接层是否正确，以及是否具备
**基础感觉—运动能力**。**不是**让果蝇学会玩 Doom。全程没有奖励、没有学习循环、
没有行为策略，也没有用训练读出权重掩盖具名神经元的能力。

## 2. 环境（已冻结）
- Python：`D:\fly\doomfly\.venv-neural\Scripts\python.exe`
- 版本见 `baseline/environment.json`（Python 3.11.9 / numpy 1.26.4 / scipy 1.10.1 /
  vizdoom 1.3.0 / matplotlib 3.11.2）
- 运行目录：`tests/`（先 `cd` 进去，因为各脚本用相对引用定位 `r16.py`）

## 3. 一键复现
```powershell
cd D:\doom\code\rounds\2026-12-07-r16-validation\tests
$py = "D:\fly\doomfly\.venv-neural\Scripts\python.exe"
& $py t00_env.py
& $py t00_named_only.py --steps 10 --tag plain
& $py t00_named_only.py --steps 10 --poison
& $py t01_identity.py
& $py t02_matrix.py
& $py t03_vision.py
& $py t04_dynamics.py
& $py t05_decoder.py
& $py t06_engine.py
& $py t07_calibration.py
& $py t08_okr.py
& $py t09_behaviour.py
& $py t10_closedloop.py
& $py t11_baseline.py
& $py t12_negative.py
```
（T10/T11 各含多次 ViZDoom 冷启动，单条约 5–8 分钟；T12 会重启 7 次测试副本，
整轮约 30–60 分钟。已完成结果见 `out/`，无需重跑即可复现报告。）

## 4. 结果汇总
- 总表：`out/summary.csv`、`out/summary.json`
- 门槛判定：`learning_gate.json`（`NOT_READY`）
- 报告：`REPORT.md`

## 5. 交付结构
| 目录/文件 | 内容 |
|---|---|
| `baseline/` | 环境冻结、命令记录、R15→R16 的 `changes.diff` |
| `tests/` | T00–T12 全部测试代码 |
| `out/` | 每项原始数据 + `summary.csv/json` |
| `out_t12/` | 验收器负对照的隔离结果（7 项注入） |
| `figures/` | 本轮实测图；`../2026-12-07-fly-brain-live/` 为**历史结果**（R15，非本轮） |
| `figures/R16_实测_T10_闭环_named-only.gif` | 本轮实测动图，含 run_id/模式/条件 |
| `logs/` | 每次运行日志 |
| `REPORT.md` | 验收报告 |
| `learning_gate.json` | 进入学习阶段的判定 |

## 6. 关于“历史结果 vs 本轮实测”
- `../2026-12-07-fly-brain-live/fly_brain_scenes.gif` 等是 **R15 历史结果**，仅作基线参考，不作为
  R16 任何 PASS/FAIL 的依据。
- 本轮唯一新 GIF 是 `figures/R16_实测_T10_闭环_named-only.gif`，标题内嵌
  `run_id / 模式(named-only) / 条件(closed-loop) / step / 真实动作`，随图动画显示位姿。

## 7. 结论速览
- **L1–L3 通过**：身份、矩阵、视觉注入、动力学、解码、引擎、标定都正确 —— 接口可控。
- **L4/L5 未通过**：见下三条根因。
  1. T08：DNa02 对视动刺激不区分运动方向，左右通道同时饱和。
  2. T09：后退通道未接入 `arena.act`；MN9 开火标尺无区分度。
  3. T10：命令量级低于引擎死区（≈0.1），闭环无法产生实际位姿变化。
- **结论**：连接层“接口可控”已成立；但**尚不具备基础自主行动能力**，
  **暂不能进入游戏学习阶段**。详见 `REPORT.md` 第 4 节。
