# A · 冻结闭环盘点

**A1 资产与入口 PASS，A2 两 tic smoke PASS。** 路径和结果范围见 [baseline_manifest.json](baseline_manifest.json)、[asset_audit.json](asset_audit.json)、[csr_check.json](csr_check.json)。

| 根目录 | 本次实际用途 | 版本及本地状态 |
|---|---|---|
| `D:\doom` | 项目文档、`code/live`、2026-11-24 档案，新增诊断 | `f5dd96bb38b3b765db50ee836e47cf2656fd11e5`。live 与当前七份专项 Markdown 在原有未跟踪目录/文件中。跟踪 README 有修改，大量跟踪文件已删除 |
| `D:\fly\doomfly` | **实际导入**的 `doom.engine` 与 `doom.game`，venv、MaleCNS 原料、规范化表、运行图和 manifest | `71ecf53d78eaffaf1a57ed7b0ccf5d458abc9f33`。有大量原有删除和未跟踪文件。现存三个修改为两个 `clang++ → g++` 替换和 manifest 中三个 readout 条目移位及说明更新。生产 `engine.py / prepare.py / game.py` 无本地跟踪差异 |
| `D:\doomfly` | 上游只读参考和历史数据审计 | 同一 HEAD，工作区干净。该路径的运行目录只有 manifest，项目实际运行依赖上一行路径 |
| `D:\fly\brain-snapshot\v0-original\malecns_v1` | 只读冻结快照 | 三份原始 feather 与 `normalized`、source lock |

读取当前 `docs/STATUS.md`、`LIVE_LOOP.md`、`REPORT_2026-11-24.md`、`01–04`、档案 `00_决策与进度.md`/legacy 约束、判定报告及 CSV/JSON。检查 `loop, brain, retina, readout, stim_table, visual_control, survival_baseline, discover_readout, graded*` 与 runtime/upstream 的 `engine, prepare, game, transmitters, native, kernel.cpp`、历史 Brian2 用例。Git 证据含三根的 HEAD、状态、diff 文件名与既有修改补丁。空的上游状态 / diff 输出没有内容。

## 约束和冲突

- 主根当前顶层 `AGENTS.md`、`program.md` 已删除。从 `HEAD` 与 `00_archive/2026-11-24/legacy_root` 读规则，同时读两份 Doomfly `AGENTS.md`。历史训练工作流要求工作树干净、提交、失败回退与过期 checkpoint 清理。用户明确要求保留当前未提交工作、禁止自动提交、reset 和删除证据，并指定新增文件放独立诊断目录。历史工作流针对训练，诊断沿用资源、不改图、保留负结果和测试隔离约束。
- 直接从 HEAD 提取旧门禁实现及配置到诊断目录，未恢复旧训练栈。全图每次保留原配置 RAM 1.5 GiB、commit 2.0 GiB，加双 3 GiB 余量。CPU 微图预算 0.5/0.75 GiB，加同样余量。原监视器保留运行时停止阈值。各次门禁均通过，日志记录采样峰值及进程树限制。
- 运行图和 manifest 只读访问。运行原料的 `annotations.feather` 与 `edges.feather` 各有两个硬链接，见 `asset_audit.json` 的 link count 与文件 ID。未编辑任一别名。官方注释、递质两份在 runtime 与 v0 的重算 SHA-256 均符合 source lock。1.05 GB 官方 edges 仅核对大小、文件 ID 与锁中预期值，历史取证 SHA-256 有记录，本次没有重算官方原始边。

## 本机运行链路

| 项目 | 实测或可定位值 |
|---|---|
| 解释器 / 主要依赖 | `D:\fly\doomfly\.venv-neural\Scripts\python.exe`，Python 3.11.9、ViZDoom 1.3.0、Numba 0.61.2、NumPy 1.26.4、Brian2 2.5.1、PyArrow 20.0.0 |
| CLI | `--scenario --ticks --no-view --log --snapshot --mode --neural-ms --injected --cpg`，默认 defend_the_center、200 tics、lattice。无 `--viewport` 和 `--retina-gain`。证据 `live-help-utf8.log` 与 `loop.py:175–191`。首次 PowerShell 管道的 help 日志有中文编码错误，原件保留 |
| 物理与神经时钟 | 实测 ViZDoom 默认 35 tics/s。`doom/game.py:51–55` 每一步只调用一次 `make_action(...,1)`，无额外 frame skip/repeat。RGB24 640×480。CLI 请求 10000/35 ≈285.714 ms/tic，`StimBrain.step` 量化为 2,857 步或 285.7 ms，直接调用 `loop.run` 默认 100 ms。readout 的分母仍为请求时长 |
| 分辨率、输入及适应 | `retina.py:36–74,207–240`，32×32/眼，σ 2.6° 为建模参数，Hill k=0.35，适应系数 1/8 每输入帧，指数等效约 7.49 帧（CLI 下约 2.14 脑秒，100 ms 重放下约 0.749 脑秒）。`brain.py:43–48` 的另一低通为 10 ms 但每帧只更新一次；帧内驱动恒定 |
| 固定偏置、有效增益 | 板层 +12 mV 等效驱动，sugar 默认关闭。`loop.py:131–132` 传逐眼 `rgain`，`brain.py:45–48` 在有向量时舍弃标量。实际光输入乘数为 1 或约 1.905。`visual_control.py:57–60` 显式传 `20 * rgain` |
| 读出滤波 | `readout.py:80–90` 的 turn/forward 为 τ=0.1 s 指数低通；默认 attack 是当帧任意 MN9 spike。注入/CPG attack 为三 tic 历史，窗口分母固定为三帧，即默认 CLI 约 857 ms，100 ms 重放相当于 300 ms。回合 reset 路径只显式 reset Retina，脑/读出无同处 reset（`loop.py:95–99`） |
| 2 tic smoke | 默认时钟、seed 41027、无窗口、生产模型与固定读出。结束时共 571.4 ms 脑时间。两 tic 78,248 与 76,401 spikes，turn 0.9897 与 1.3764，forward 1.9794 与 1.5982、attack 0/0。墙钟 `run()` 5.8 s。只验证链路调用和输出，不作行为评估。ViZDoom 自动生成的 `_vizdoom.ini` 保留在诊断 CWD |

## 数据版本

当前图 SHA-256 `f4d41f011e97e510761d011634891b1c082f61f91463eb586ee9cf8c6371b1d1`，历史审计封存 hash 为 `346b8af85a11af13b8324e18669812c1924569e7d1adcb4e6f45cc461a2c344b`。二者字节指纹不同，变化来源 UNVERIFIED。逐一核对当前 CSR 与 v0 同哈希规范化表的 25,582,938 条边，目标与 signed weight 错配 0，缺边 0。重算 166,700 节点、124,177,617 contacts、10,299,701 单接触边和 101 自连，并核对全部 graph ID、超类及 manifest readout 类型和侧别。以上范围是 retained neuronal entries。上游历史审计声明原官方平表为 151,856,684 行、311,833,243 contacts（`D:\doomfly\outputs\doom\audit\data-integrity.json:12–19`）。官方平表逐行重联和旧 NPZ 的视网膜数组字节一致性 UNVERIFIED。
