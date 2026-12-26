# 运行与排查

[项目首页](../README.md) · [零训练基线](experiments.md)

## Windows 运行入口

从项目根目录执行。当前本地环境使用 `D:\fly\doomfly\.venv-neural`，包含 Python、ViZDoom 和仿真依赖。

```powershell
Set-Location D:\doom
$python = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'

# 打开使用具名神经元读出的观察界面
& $python -B scripts/run_doomfly.py view

# 运行真实引擎转向对照，含受控光流和实时画面闭环
& $python -B scripts/run_doomfly.py verify-turning

# 只测实时画面闭环，输出到新目录
& $python -B scripts/run_doomfly.py verify-turning --suite closed-loop --output runs/static-target-check
```

观察界面默认用 `biological` 具名读出。另一个 `bci` 选项对应作者的工程映射。转向验收命令独立比较原始读出和两种适应式读出，含当前标定量程。它使用无战斗测试地图，游戏事件记录与移动执行分开。

新报告默认位于 `runs/visual-turning/` 下的独立时间戳目录。查看 `report.json` 的运行状态及每个试次的 `raw.npz` 和逐步报告。`COMPLETE_DATA_COLLECTION` 表示数据已采齐，能力结论由各项指标和对照决定。

## 检查移动目标有没有进入复眼

```powershell
& $python -B scripts/probe_visual_target.py runs/visual-target/doom-check --source doom

# 复分析已录制的画面，输出到独立目录
& $python -B scripts/probe_visual_target.py runs/visual-target/replay-check --source replay --capture-dir runs/visual-target/doom-check
```

这个入口固定相机，每两游戏 tic 采集一帧，不提交移动或开火。模型收到 RGB，怪物标签和场景坐标用来核对轮廓、位置、距离和命中眼柱数。`report.json` 分别记录横移、轮廓面积增长和神经活动变化，`retina_and_activity.npz` 保存逐帧数据。目标静止也能完成覆盖分析。新录像会记录游戏世界中的目标距离，旧录像只能报告画面轮廓是否变大。用 `--source controlled` 可做录制背景上的方块尺寸对照，其结果仅用于采样与信号定位。

## R21：静态方块的左右位置探针

```powershell
& $python -B scripts/probe_static_position.py runs/r21-static/check12 --steps 12
```

使用未占用的输出目录。固定相机，在平灰、纹理和一张录像背景上叠加暗方块，每个场景重置神经状态，从第一帧起保持画面不变。只在平灰和纹理背景的 ±10°、±20°、±30° 上拟合离线线性探针；不修改脑图，不向游戏发送动作。`report.json` 的 `angle`、`background`、`both` 分别表示留出角度、留出背景和两者同时留出。正角在画面左侧。无叠加和居中场景不计入左右评分。`runtime_checks` 是平灰 ±10° 两例的原版 R20 核对，其余场景只算观测分支。`states.npz` 保存末步特征，行序与 `cases` 一致。这里测的是方块位置可读性，不是敌人识别或闭环控制。

## R22：直接连接 DNa02 的突触扰动

```powershell
& $python -B scripts/probe_static_pathways.py runs/r22-static/check
```

依赖 R21 的 `runs/r21-static/held40`（40 步）和 `runs/r21-static/initial`（12 步），可用 `--root` 替换父目录。先用 40 步平灰和纹理背景 ±10°、±20°、±30° 的中枢末态，按对左右 DNa02 输入差的镜像贡献筛选前 8 个同向具名类型。只改它们到 DNa02 的直接边：`aligned` 对有利组增强 10%、不利组减弱 10%，`reverse` 相反。三组从初态重跑 12 步房间背景，并与 R21 原始输出核对。报告单位为 10⁻⁶，**左减右**，与 R21 的原始差值符号相反。比较同角度左目标减右目标的差值，正值代表顺序正确；还需检查各自的绝对符号和空场偏移。无游戏动作、无持久权重更新。

## R23：静态左右对称的内部突触增益训练

```powershell
& $python -B scripts/train_static_symmetry.py runs/r23-static/symmetry-check
```

默认依赖 `runs/r21-static/held40` 的缓存，可用 `--root` 替换。仅拟合平灰、纹理的 24 个场景（含 ±15°、±25°、居中及无目标），对中枢和视觉投射神经元到两枚 DNa02 的已有边训练独立正增益，不新增连接、不翻转突触符号。对照范围为 0.5～2 倍、0.1～4 倍，使用变化正则；优化器收敛不代表行为达标。

`fit.json` 保存代理拟合结果及缓存哈希，`*_edges.npz` 保存每条边的原始权重和增益；不覆盖原始脑图。随后原网与两个候选分别重跑完整循环网络，每个场景 40 步，验证固定新角度 ±12°、±22°，并检查居中、无目标。房间背景此前已参与探索，不能称为全新独立背景。额外四个平灰旧场景用于核对原网复跑与缓存的一致性，不混入验证评分。`replay.npz` 保存全部 DNa02 时序，分块文件支持排查中断。

`report.json` 的 `correct` 检查偏侧输出符号；`pairs` 同时报左右值、方向是否均正确及相对不对称误差 `abs(left+right)/(abs(left)+abs(right))`；`blank_center_max_abs` 检查无目标和居中偏置。零输出不算方向正确。报告单位为 10⁻⁶ DNa02 左减右，不是游戏转角或已经提交的转向命令。本轮是局部冻结上游代理训练、全网复验，不是 BPTT，也没有验证闭环动作或运动条纹回归；不能据此直接宣称学会游戏转向。R20 参考差分会抵消首帧静态输入，本入口不使用该差分。

## 静态读出管道与真实游戏定向验收

```powershell
# 固定静态画面，核对非零读出；不要求未训练脑网方向天然正确
& $python -B scripts/check_static_turn.py runs/r24-static/pipeline-check --checkpoint runs/r23-static/symmetry-v1/bounded4_edges.npz

# 真实渲染闭环，禁用前进、开火，仅测定向
& $python -B scripts/check_static_turn.py runs/r24-static/game-check --checkpoint runs/r23-static/symmetry-v1/bounded4_edges.npz --game --steps 40
```

`StaticTurnRuntime` 使用固定 R20 标定量程，将左 DNa02 减右 DNa02 直接解码为正向左转，不减去当前场景的慢参考，不接收目标位置。它是显式选择的新入口，不覆盖原 R20 或更改默认观察界面。检查点仅应用到独立脑网实例，检查原权重、已有边及正增益。

游戏模式使用真实 ViZDoom 的绿色墙板目标，并从 ±12°、0° 初始误差起步。世界坐标只用于验收计算，不进入控制器；逐步记录误差、命令与引擎实际转角，`held_within_2_degrees` 要求末五步误差均不超过 2°。这是墙板定向，不等于敌人识别，也不保证暗方块训练能跨外观成功。游戏模式遵循已有引擎锁，不停止其他引擎进程。必须检查完整时序，避免只看第 40 步而遗漏启动时反向转动。

## R24：小角度、房间背景与迭代重拟合

```powershell
# 使用包含 ViZDoom 的项目环境；默认两轮、每场景20步
& $python -B scripts/train_static_refinement.py runs/r24-static-refinement-check --steps 20 --rounds 2

# 中断后使用相同参数与目录续跑；脚本、依赖和输入哈希必须一致
& $python -B scripts/train_static_refinement.py runs/r24-static-refinement-check --steps 20 --rounds 2 --resume

# 检查点生成后单独做真实游戏验收，不与训练并行启动引擎
& $python -B scripts/check_static_turn.py runs/r24-static/refined-game-check --checkpoint runs/r24-static-refinement-check/round_02_edges.npz --game --steps 40
```

训练集有36场景：平灰、纹理、录像房间背景，各含无目标、居中和 ±5°、±8°、±12°、±20°、±30° 暗方块。另留出26场景，检查 ±6°、±10°、±16° 及镜像房间；镜像不是独立新房间。只训练已有 central/VP→DNa02 边的正增益，累积范围0.1～4倍，不覆盖原始脑图。量程固定为原 R20 标定值，监督目标为 `angle/60`；空场和中心权重12，镜像配对权重4。

每轮执行完整循环网采样、冻结局部状态构造末子步 Jacobian、L-BFGS-B 拟合、完整循环网复验，再重新采样拟合下一轮。**这不是 BPTT，也不是完整循环网的精确梯度。当前优化目标仍是末态，并非多时刻联合训练**；报告额外保存全时序、第8/12/20步指标及反向瞬态，不能拿末态改善代替全时程正确。

`round_XX_edges.npz` 保存兼容静态运行时的检查点；分块缓存及检查点附 SHA256，`--resume` 校验配置、源文件、脑图和输入。`COMPLETE` 只表示运行完成，`MET_OFFLINE_TOLERANCE` 只检查末态离线误差，不代表游戏成功。真实闭环还必须检查误差收敛、居中保持和左右对称，且绿色墙板与训练暗方块存在外观差异。

## 目录与依赖

| 位置 | 用途 |
|---|---|
| [`scripts/`](../scripts/) | 当前的通用启动入口及项目工具。 |
| [`code/rounds/`](../code/rounds/) | 实验实现、源版本说明及已有实测证据。历史目录名和相对依赖仍用于复跑。 |
| [`code/live/`](../code/live/) | 较早的实时闭环代码。 |
| [`code/flyrl_turn/`](../code/flyrl_turn/) 和 [`code/flyrl_turn_train/`](../code/flyrl_turn_train/) | 单独的转向和训练试验框架。 |
| `D:\fly\doomfly`、`D:\fly\connectome_raw` | 本机外部依赖，包含引擎环境、读出清单、编译脑图、眼几何和分级视觉模型。 |

## 常见问题

- **ViZDoom 初始化报队列拒绝访问。** 确认其他实例已退出，使用之前能正常启动的环境串行执行，并保留失败日志。相同电脑已有成功运行记录。未经确认的共享队列文件和锁文件应交给其拥有者处理。
- **画面方向可能读反。** 先用不经过神经网络的已知左右转命令校验引擎，再用可测相位位移的条纹校验输入方向。测快速周期条纹时，每次采样的位移要小于半个周期。
- **命令显示非零，角色没动。** 同时看截幅前信号、提交给引擎的命令和实际位姿。小命令可能落在执行器分辨率以下，按工作区间测量。
- **静止还在转。** 用画面固定时的原始左右差和执行转角定位偏置；用刺激停止后的完整时间序列区分短暂余转和持续自转。
- **样本太少或没有遇到障碍。** 保留原始数据并记录未覆盖的条件。造一个起点确实会进入障碍感知范围的场景，再判断是否停步或避开。

复跑时保留模型、标定、入口和数据哈希，记录使用的视野覆盖与掩码。外部脑图、以往真实运行和反例都属于可溯源证据，应独立保存。
