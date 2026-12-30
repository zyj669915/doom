# DoomFly 接手说明

当前主线是 [R57 MaleCNS 方案](docs/R57-MaleCNS-plan.md)。先读[问题清单](docs/R57-findings.md)。旧版队列、演示生成和自动续训指令均为历史记录。新训练尚未启动。

## 换机后先准备什么

Git 克隆只提供项目代码、文档和部分历史数据。以下为本机复现所需的外部文件，默认不入库。缺失时只能审阅方案，不能声称重现了旧权重起点。

| 内容 | 本机位置与说明 |
|---|---|
| 原始图 | `D:\fly\brain-snapshot\v0-original\malecns_v1\`，另核对 `D:\fly\brain-snapshot\SNAPSHOT.md` 和 `source.lock.json` |
| 上游环境 | `D:\fly\doomfly\`，本机历史 Python 为 `.venv-neural\Scripts\python.exe`，另需相应版本 ViZDoom 与原版 Freedoom WAD |
| 白点父本 | `runs/r54/sup.npz`，85,059 项增益，SHA256 为 `2E08072882D3C111A25303F02173367EB8A9251749AD959810777F2AE91898A9` |
| 小范围组 | `runs/r55-real-enemy-attempt2/edges.npz`，3,009 条边，SHA256 为 `F28FB0A7ADC1B00EA7E345C31A2DD4DB21804D6ABAD2C664AD7FE539A730225C` |
| 历史审计 | [已保存数字](docs/R56-audit.json)。重跑 [r56_audit.py](scripts/r56_audit.py) 另需本地 R48、R54、R55 原始日志、缓存和划分文件 |

以上为关键依赖清单，尚未在干净克隆上完整复现。另一台电脑的第十轮请另备代码版本、权重、逐局按键与动作日志、地图和随机种子。不能假设其 3,009 条边与本机相同。

## 从哪里接手

1. 对照 [r46_probe.prepare](scripts/r46_probe.py) 与 [Fast.calc](scripts/r41_fast.py)，记录固定输入、覆盖行和读出符号。确认本机 [r55_pathway_pilot.py](scripts/r55_pathway_pilot.py) 依赖的实际边集。不要直接将旧索引扩到全图。
2. 按方案先做稀疏实现与旧版前向、梯度一致性检查，再估算可用设备的批量和内存。当前没有可直接运行的 R57 训练命令。
3. 合并两机地图暴露清单，按地图锁定留出集后再采集。历史原生关卡的 HUD、视野和按键要求见[运行说明](docs/runbook.md)和[旧方案](docs/R56-plan.md)。新输出使用独立目录，不覆盖旧父本。

本机可在项目根目录用 PowerShell 只读核对关键文件。

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath 'runs/r54/sup.npz','runs/r55-real-enemy-attempt2/edges.npz'
```

旧版首页与交接页保存在 Git 提交 `674587814f064c334135c6b5db41b70fcbfc7d81`。可用 `git show 6745878:HANDOFF.md` 查阅。
