# CODE_VERSIONS — 实际运行版本与历史版本

## 实际运行（本轮全部实验）

- `copies/arm_D/live/` ← 复制自 `D:\doom\diagnostics\2026-11-30-continuous-dev\copies\arm_D\live`，与 `D:\doom\code\live` 的 brain/loop/readout/retina/vnc_cpg/__init__ 六文件逐字节一致。
- 关键差异（相对 arm_A 基线）：
  - `brain.py` +10 行 active-set 唤醒（`pending` 逻辑）。
  - `loop.py` 1 行 `retina_gain * retina.rgain`。
- 引擎 `D:\fly\doomfly\doom\{engine.py,game.py}` 与上游 `D:\doomfly\doom` 同名文件逐字节一致，本轮未改。
- 连接组 `outputs/doom/malecns_v1/graph.npz`（238.6 MiB，sha256 f4d41f01…）只读。

## 历史基线（仅对照，未在本轮运行）

- `copies/arm_A/live/`：旧版 `brain.py`（无 active 唤醒）、`loop.py`（无 rgain）；其余同 D。
- `D:\doom\code\live`：当前主仓库版本，等于 arm_A 与 arm_D 的共同基线（除上述两处）。
- 旧验证布局 41047/41057：只作历史诊断，未用于本轮调参。

## 本轮新增源码（仅诊断目录，不改主仓库）

- `t14_retina.py` / `t15_openloop.py` / `t16_decoder.py` / `t17_closedloop.py`
- `t18_pathway.py` / `t19_dynamics.py` / `t20_channels.py` / `t21_training.py`
- `training_gate_v2.py`（加固门禁，未接入主流程）
- `guard.py`（继承门禁，仅扩展任务预算表）
- `arena_pilot.py` / `game_pilot.py`（复制自上一轮，用于渲染与常量，未修改算法）

## 未改动的红线资产

`brain-snapshot/v0-original`、官方 `connectome_data` feather、`graph.npz`、上游克隆 `D:\doomfly`。
