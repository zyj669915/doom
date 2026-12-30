# DoomFly · MaleCNS × ViZDoom

研究问题是，保持果蝇连接组的接线与模型中的兴奋、抑制符号，只调整已有连接的强弱，能否让角色在原始游戏画面里自主转向敌人并停稳？

**当前阶段为 R57 方案设计。** 本仓库尚未实现 R57 全脑训练器，也没有通过原生陌生地图的敌人锁定验收。未启动新训练。

[一分钟说明](docs/R57-brief.md) · [完整训练方案](docs/R57-MaleCNS-plan.md) · [问题与依据](docs/R57-findings.md) · [接手与依赖](HANDOFF.md)

## 已有证据

- [R53](docs/R53-brief.md) 和 [R54](docs/R54-brief.md) 记录了人工光点定向及追踪。光点成功只证明特定刺激下的控制能力。
- [真实敌人试验与奖励复核](docs/R56-review.md)记录了小样本泛化失败和配对奖励对动作的影响。历史失败结果用于选择下一步实验。
- [R57](docs/R57-MaleCNS-plan.md) 比较冻结、小范围调权和扩大可学习范围。首先只测转向，暂不训练前进和开火。

## 实验边界

原生地图保留背景、HUD、武器和正常游戏行为。推理只接收 RGB，经固定复眼、脑网和固定动作读出。标签、坐标、阵营和深度不能参与决策。禁用外部分类器、扫视脚本及辅助瞄准。R28–R30 混合系统和 [R34 固定训练房](docs/live-aim.md)的成绩不能代替独立验收。

## 仓库结构

| 路径 | 内容 |
|---|---|
| [scripts](scripts/) | 采集、推理、历史训练及核算脚本，各轮参数不能混用 |
| [docs](docs/) | 方案、结果、[文献](docs/training-references.md)和[历史运行说明](docs/runbook.md) |
| [code/rounds](code/rounds/) | 历史实现与原始报告，保留复现路径 |
| [data](data/) | 已入库的历史数据与元数据，部分配套二进制需另备 |
| `runs/` | 本地缓存、权重与实验输出，默认不入库 |

上游为 [nftechie/doomfly](https://github.com/nftechie/doomfly)。本分支的训练和动作接口已有变动。首次接手先核对 [HANDOFF](HANDOFF.md)，旧文档里的“当前”“下一步”只代表各自写作时的状态。
