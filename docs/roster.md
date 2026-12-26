# R28 静态怪物与友方士兵识别

[视频](../runs/r28-v5/R28-visual.mp4)展示实机静帧和事后标记。模型最多报一个目标，输入为一张 320×240、水平视野 120° 的 RGB 图。本轮没有转头、行走、开火或多人联机测试。R27 全脑转向控制器和默认游戏入口没有更换。

## 考试范围

原考场没有队友。本轮在 ViZDoom 1.3.0 的 Freedoom 2 资源中使用 17 种标准攻击型怪物，编号按本机 vizdoom.pk3 的 mapinfo/doomitems.txt 和 freedoom2.wad 地图里的 THINGS 核对。使用引擎类名，画面来自 Freedoom。没有将地图机关、最终关生成器、被动可破坏物、未放入这些地图的扩展角色列作普通攻击怪物。

DoomImp、Demon、BaronOfHell、Zombieman、Cacodemon、LostSoul、ShotgunGuy、Spectre、Archvile、ChaingunGuy、Revenant、Fatso、Arachnotron、HellKnight、PainElemental、Cyberdemon、SpiderMastermind。

测试地图放入带 friend 标志的 MarinePistol（9104）。角色都处于休眠状态，士兵是友方 NPC，并非在线玩家。敌友同屏时各一个，做左右互换。所有怪物面对相同的世界方向。未测试背影、运动动画、遮挡、多敌人选择或陌生地图。

有敌人时必须同时报敌、选对种类、水平偏角误差不超过 2°。无敌人时不得报敌。统计单位是渲染画面，同一外观相邻视角相关，513 个样本共 490 张不同 RGB 图，不应推算成任意对局的识别率。

| 场景 | 敌人种类与定位均正确 | 只含士兵或空房时误报 | 最大水平误差 |
|---|---:|---:|---:|
| [210 灰房间](../runs/r28-v5/r28-hold-flat-test.json) | 119/119 | 0/14 | 1.31° |
| [210 砖墙房间](../runs/r28-v5/r28-hold-room-test.json) | 119/119 | 0/14 | 1.31° |
| [210 左敌右友](../runs/r28-v5/r28-hold-left-test.json) | 51/51 | 0/6 | 0.93° |
| [210 右敌左友](../runs/r28-v5/r28-hold-right-test.json) | 51/51 | 0/6 | 0.75° |
| [218 新距离灰房间](../runs/r28-v5/r28-hold-fresh-test.json) | 119/119 | 0/14 | 1.13° |

459 张含敌人，所有 17 类各 27 张均判对。平均绝对角误差 0.384°，第 95 百分位 0.914°。友军独处 27 张和空房 27 张均未误报。模型只选择一个目标，敌友同屏 102 张全部选中敌人。210 灰房间曾暴露大型怪物边缘误判，调整排序后复测通过。218 测试在权重、排序和阈值冻结后另行采集。距离按正前方地图单位计。

**同外观换阵营无法通过。** 给 DoomImp 设置友方标记，保持其他条件不变。三个单目标考场的 21 对图逐像素一致，模型把这 21 张友军图全判为敌人。[反例记录](../runs/r28-v5/identity-control.json)。它们单列在视频末尾。若计入这组反例，只有友军时总误报为 21/48。外观相同的阵营若要可靠区分，需要额外的可见队标或游戏提供的阵营信息。该模型不适合作为单独的开火许可。

## 如何训练和识别

1. 从头部固定的游戏视角采集四组训练图。灰房间距离 190 和 235，砖墙房间 172 和 230。每种角色每组 31 个视角。训练时用几何标签确定正样本中心，并加入相邻位置、友方士兵、空房、R26/R27 箱子等负样本。开发集另取 202 和 198，选取正负分数间隙的中点作为阈值。
2. 这次单独构建了局部视觉分支。对每张图沿水平扫描 95 个候选中心，每次将局部窗口重映射到 571 个眼柱方向。提取平滑亮度、局部明暗差、绿蓝差。这些是工程预处理，并非原始 R27 单次投影。每个方向取三条已有的传入视觉连接，目标神经元互不重复。用实际连接的权重、正增益与 tanh 计算一次响应。没有推进完整循环脑网。
3. 训练时对每一类抽取 8 个局部样本，做 220 次 Adam 更新，让同类神经反应的余弦相似度超过最相似的异类反应。只调 1,713 条连接的正增益，限制在 0.1 到 4 倍。读出另用 15,828 个标注窗口的响应组成样本库。仅加载 edges.npz 无法复现识别，必须配合样本库、扫描方法与阈值。未单独证明训练增益相对样本库的贡献。
4. 识别时，每个窗口得到最高怪物相似度 P 和最高非敌人相似度 N。按 P − 0.55 × max(N, 0.48) 选一个最佳位置。该处 P − N 超过开发集阈值 −0.06283 才报敌。分数是差值，不是概率。种类由最相似的正样本给出，偏角通过相机投影换算。阵营、世界坐标和引擎标签均未输入识别器。它识别的是外观。

## 文件和运行

[训练和扫描](../scripts/roster_vision.py) · [场景生成](../scripts/roster.py) · [验收](../scripts/roster_exam.py) · [视频导出](../scripts/render_roster_exam.py) · [完整视觉模型](../runs/r28-v5/vision.npz) · [决策参数](../runs/r28-v5/decision.json)

在项目根目录运行。原数据和结果在本地 runs 下。训练时选新的输出目录。R28 的单图入口没有接管游戏动作。

~~~powershell
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B scripts/roster_exam.py runs/r28-v5 --image runs/r28-hold-left/65.png
& $py -B scripts/roster_vision.py runs/rebuild28 --train runs/r28-190 runs/r28-230 runs/r28-172 runs/r28-235 --eval runs/r28-dev runs/r28-devroom
& $py -B scripts/roster_exam.py runs/rebuild28 --calibrate --test runs/r28-hold-flat runs/r28-hold-room runs/r28-hold-left runs/r28-hold-right runs/r28-hold-fresh --control runs/r28-hold-flat runs/r28-hold-room runs/r28-hold-fresh
python -B scripts/render_roster_exam.py runs/rebuild28 runs/rebuild28/video.mp4
~~~
