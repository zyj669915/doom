# 果蝇 × Freedoom 2 交接

**R55 新方案（尚未启动训练）**　[真实敌人训练执行与交接方案](docs/R55-plan.md)。2026-12-24 本次核查未找到先前落盘的 R55–R57 方案或产物，因此新建此方案。先完成环境复验、原图冻结基线和开火通路审计；不得把 R54 白点成绩当作真实敌人能力。

**R54 已完成的白点实验**　[移动光点实机验收和对照](docs/R54-brief.md) · [交接](runs/r54/START.md)。已冻结 R53，保留两轮独立记录。

**R53 历史入口**　[实机验收与交接](docs/R53-brief.md) · [对照报告](runs/r53/REPORT.md)。已完成白点闭环，保留冻结权重和验收记录。

**R52 历史入口**　[R52 接手与续跑](runs/r52/START.md) · [训练方案](docs/R52-plan.md) · [完整脑网回放进度](runs/r52/REPORT.md)。下方旧轮次入口仅供追溯，请勿启动旧队列。

**R41 最新入口**　先读 [R41 续训记录](docs/r41-execution.md)。旧时序训练已暂停，新队列位于 runs/r41。先看 campaign.log、campaign.err 和两组 progress.json，禁止重复启动。以下为历史说明。

**当前入口**　请先读 [R40 分阶段训练执行书](docs/r40-execution.md)。R38 盲测及 R39 扩样开发均未通过。R40 目前只有方案、库存检查与回路审计，尚未训练。先执行文档第 1 节，再实现第一阶段。以下 R37 内容为历史记录。

[R37 原生关卡静态训练与奖励对照](docs/r37-native.md)已完成开发验证，尚未通过第一阶段。保留原背景与 HUD，未启用无敌或改视野。不要把 R34 灰房成绩当作原关卡成绩。后续从 scripts/r37_collect.py 和 scripts/r37_adapt.py 接手，勿直接复用会发送 god 和 fov 指令的 R36 采集脚本。

工作目录为 `D:\doom`。下一步目标是原生单人关卡里的视觉定向与开火。用户要求保留原游戏背景和玩法，不造队友、改颜色、替换地图或给敌人加标记。只训练连接组中已有突触的正增益，不新增连接、不反号、不训练外部识别器、控制器或动作头。运行时只给脑网原始 RGB 经固定复眼投影得到的输入。不能把标签、坐标、阵营、自动地图、深度或游戏变量接到决策链。离线监督与评分须和推理隔离。禁止按真值自动转向或扣扳机。

## 已完成的实验

R34 是真实引擎里的自建灰房单目标训练。距离 210，初始水平偏角 ±15°，17 种静止怪物各测左右，另有两类人为友军和空房。关闭 HUD 和武器，只测试原地水平转向。40 场全过，1,280 次指令已从 RGB 独立复算。使用这些场景训练过，不能当作原关卡、物种分类、混战、移动追踪、开火或独立盲测成绩。R28–30 含外部模块，不用于纯脑网推理。

| 用途 | 相对于 D:\doom 的路径 |
|---|---|
| 最终权重 | [runs/r34-approach/brain5.npz](runs/r34-approach/brain5.npz) |
| 实机测试和记分 | [scripts/live_aim.py](scripts/live_aim.py)，[scripts/audit_live_aim.py](scripts/audit_live_aim.py) |
| 脑网推理与原有读出 | [scripts/brain_tracking.py](scripts/brain_tracking.py) 的 Brain， [scripts/static_turn_runtime.py](scripts/static_turn_runtime.py)，[scripts/neural_guard.py](scripts/neural_guard.py) |
| 神经动力学 | [hybrid_runtime.py](code/rounds/2026-12-07-r17-interface-repair/hybrid_runtime.py)，[named_runtime.py](code/rounds/2026-12-07-fly-brain-live/named_runtime.py) |
| 原实验动作接口 | [scripts/tracking_cases.py](scripts/tracking_cases.py) 的 act 只传转向和零前进。Brain.step 只返回 turn。底层即使有 attack 通道也未验收开火 |
| 实验地图和友军 | [arena.py](code/rounds/2026-12-06-doom-vision-r14/arena.py) 的 make_map 和 Arena，[scripts/roster.py](scripts/roster.py) 的 stage，[scripts/team_uniform.py](scripts/team_uniform.py) 的 uniform_stage |
| 训练关键脚本 | [aim_sequence.py](scripts/aim_sequence.py) 连续轨迹训练，[aim_deriv.py](scripts/aim_deriv.py) 求逐步敏感性，[aim_stable.py](scripts/aim_stable.py) 抑制漂移，[aim_approach.py](scripts/aim_approach.py) 修正临界偏角。最后一轮针对同一考场做过微调 |
| 复验与视频 | [说明](docs/live-aim.md)，[成绩](runs/r34-final/audit.json)，[复算](runs/r34-final/rgb-replay.json)，[视频](runs/r34-final/R34-live.mp4) |

权重 SHA-256 为 `045354f93f85ab1ed7debbf2a3632a0896e54a1ae1e4545b3ce9f20408ce37f6`。保留现有 runs，另建输出目录。权重文件是增益差分，需要原连接图及视觉数据。脚本通过 probe_visual_target 和 r18_acceptance 载入本机外部依赖，不能只拷贝一个 NPZ 到另一台电脑。

## 本机入口和下一步

PowerShell 中使用以下命令核对环境及原生关卡配置。

```powershell
Set-Location D:\doom
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
& $py -B -c "import vizdoom as v; print(v.__version__,v.__file__)"
Get-Content 'D:\fly\doomfly\.venv-neural\Lib\site-packages\vizdoom\scenarios\freedoom2.cfg'
Get-FileHash 'runs\r34-approach\brain5.npz'
```

1. 从 ViZDoom 1.3.0 随附的 freedoom2.cfg 和同包 freedoom2.wad 另建原生关卡入口。不要复用 Arena 初始化、make_map、stage、uniform_stage 或 live_aim 的摆位和转向校准。原地图的 32 个 THINGS 表中，9104 和 15901 的放置数均为零。第 2 至第 4 玩家出生点供联机用。原生单人无需制造队友样本。
2. 不加载自制场景 WAD，不关 HUD、武器或消息，不冻结、生成或移动怪物，不改视野、光照、贴图或出生点。原始帧留档。R34 写死 120° 水平视野，迁移前核对原游戏实际视野和投影几何。原生配置的左右转是按钮，旧实验用角度增量。先单独核验动作单位与时间步，明确记录固定接口的适配，不得引入依赖画面或目标真值的外部决策。
3. 先冻结权重做基线。按地图划分训练、开发和留出测试，避免相邻帧泄漏。原样采集正常单人游戏的可见敌人、空场、道具、尸体和遮挡。记录首次对准耗时、保持比例、失锁重获、无敌误转，并区分未看到和看到了却转错。新关卡的评分要考虑目标可见宽度和实际攻击效果，单独报告 R34 回归。
4. 同步保存开火监督样本。定向可靠后，先用原有动作读出训练开火与停火，记录有效命中、空场误射、击杀耗弹和目标消失后续射。随后加入移动、避障、开门、钥匙、出口。按正常游戏保留角色运动和背景，分阶段只改变训练目标或抽样。真正合作模式再引入原生玩家队友，单独评估误伤。

