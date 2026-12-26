# R26 敌人和箱子的辨别实验

## 考场与判分

ViZDoom 使用 320×240 正面 RGB 图和 120° 水平视野。固定玩家位置，禁用移动和射击。目标是休眠的 3001 型敌人，干扰物是用 CRATE1 贴图制作的 48×48×48 实体箱子。两者中心都在玩家前方 160、侧向 ±44 个地图单位处，偏角约 ±15.38°。下文的距离指沿初始前方的距离。灰房间和砖墙地板房间使用相同几何。测试时每步仅把当前视图投到复眼上，循环状态保留。世界坐标只用于布置和评分。

每个场景 40 步。有敌人时，末 5 步均须对准到 ±2° 内。没有敌人时，全程相对初始朝向偏移不得超过 2°。每个版本、每个场景各跑一次。每个目录下的 000.png 至 040.png 为原始游戏帧。只有 10 项全部通过才达到录像交付条件。

[灰房间左敌右箱](../runs/r26-exam/left/000.png) · [右敌左箱](../runs/r26-exam/right/000.png) · [只有箱子](../runs/r26-exam/boxL/000.png) · [砖墙房间](../runs/r26-exam/roomR/000.png)

## 复眼的分辨能力

实际网络有 1,771 个眼柱，本轮正面画面覆盖 571 个。以同视角灰房间为空白对照，任一 RGB 通道变化大于 1/255 计为一个响应眼柱。原采样左敌 11、右敌 16、左箱 22、右箱 29。同侧把敌人换成箱子，在模型利用的绿蓝通道上分别有 23、30 个眼柱变化。R25 的 21 张不同角度单敌人图中，响应范围 9 至 32 个，中位 22。[采样统计](../runs/r26-exam/density.json)

为了检查这些信号中能否读出类别，在纯灰背景下单独展示一个物体。敌人和箱子各左右两侧、每侧 26 个相同相机角度。前方距离 160 的 104 张图用于拟合线性分类器，距离 230 的另 104 张图用于测试。只输入可见眼柱的绿蓝值，扣除固定灰色。归一化组对每张图的整个向量除以其长度。九点组在每个眼柱水平和垂直方向各偏移 −1.5°、0°、+1.5°，九次取样平均为一个值，独立眼柱数不变。

| 输入 | 敌人判对 /52 | 箱子判对 /52 | 合计 /104 |
|---|---:|---:|---:|
| 原始单点 | 40 | 52 | 92 |
| 九点平均 | 10 | 52 | 62 |
| 单点并归一化 | 52 | 45 | 97 |
| 九点平均并归一化 | 52 | 52 | 104 |

[逐图分类分数](../runs/r26-pair/probe.json)。这是独立诊断，分类器从未接入动作链路。两类各只有一个外观，相邻视角高度相关。分类可利用颜色、面积、亮度等线索，不能证明学会了形状，也不能外推出复杂场景或给出最低必要密度。九点平均会平滑局部对比度，直接替换未必有利。

## 内部突触训练

R25 作为对照。R26 从原始脑图拟合 960 条已有 central/VP 到 DNa02 的连接，保持 0.1 到 4 倍正增益及原始读出。第一版使用前方 168、侧向 46 的 74 张渲染图。第二版加上前方 156、侧向 43 的 74 张图，增大无目标时后期持续偏移的惩罚。两个版本都用原始单点采样和 8 步局部导数近似，重新运行完整脑网检验。测试与训练共用房间和物体外观，且已用测试结果调整训练方案，不能视作独立盲测。

## 实机成绩

数值为判分窗口内最大绝对误差（度），小于等于 2 通过。有敌人取末五步，无敌人取全程。无需用最终单帧代替稳定性。用 verify_enemy_exam.py 检查了三个版本的 1,230 张 PNG、逐步角度和判分。

| 场景 | [R25](../runs/r26-exam/report.json) | [单距离训练](../runs/r26-retest/report.json) | [双距离训练](../runs/r26-combined-game/report.json) |
|---|---:|---:|---:|
| 左敌右箱 | 4.98 | 0.94 | 1.21 |
| 右敌左箱 | 1.14 | 0.40 | 0.27 |
| 仅左箱 | 12.11 | 11.43 | 2.0105 |
| 仅右箱 | 17.39 | 3.00 | 1.01 |
| 灰色空房 | 0 | 1.01 | 0 |
| 砖墙左敌右箱 | 14.10 | 8.15 | 10.03 |
| 砖墙右敌左箱 | 27.15 | 0.40 | 13.35 |
| 砖墙空房 | 13.55 | 7.20 | 1.9995 |
| 仅左敌 | 1.29 | 0.84 | 2.33 |
| 仅右敌 | 0.74 | 0.75 | 0.38 |
| 通过 | 4/10 | 6/10 | 6/10 |

双距离版本降低了无目标漂移，但同时损失了部分有目标时的纠偏能力。没有任何单一版本通过全部考试。两个新检查点分别为 runs/r26-fit/edges.npz 和 runs/r26-combined/edges.npz，未替换默认控制器。后续优先在相同背景、相同位置成对替换物体，测量视觉投射神经元与转向神经元各自保留的类别信息，并用新贴图和新距离独立复验。

## 复现

在项目根目录用新输出路径执行，串行使用 ViZDoom。

~~~powershell
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B scripts/exam_enemy.py runs/check26-base
& $py -B scripts/audit_enemy_density.py runs/check26-base runs/check26-base/density.json
& $py -B scripts/exam_enemy.py runs/check26-a --collect --paired
& $py -B scripts/exam_enemy.py runs/check26-b --collect --paired --distance 230 --offset 63
& $py -B scripts/audit_enemy_density.py runs/check26-a runs/check26-b/probe.json --probe-test runs/check26-b
& $py -B scripts/exam_enemy.py runs/check26-data --collect --distance 168 --offset 46
& $py -B scripts/train_enemy_exam.py runs/check26-data runs/check26-fit
& $py -B scripts/exam_enemy.py runs/check26-game --checkpoint runs/check26-fit/edges.npz
& $py -B scripts/exam_enemy.py runs/check26-near --collect --distance 156 --offset 43
& $py -B scripts/train_enemy_exam.py runs/check26-near runs/check26-both --previous runs/check26-fit
& $py -B scripts/exam_enemy.py runs/check26-game2 --checkpoint runs/check26-both/edges.npz
& $py -B scripts/verify_enemy_exam.py runs/check26-base runs/check26-game runs/check26-game2
~~~
