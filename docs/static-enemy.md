# R25 静止敌人定向实验

在 ViZDoom 的纯灰房间里放置一个休眠的 3001 型敌人。玩家位置固定，只转头。每步取一张正前方 RGB 图，投到复眼上。每次试验开始时清空神经状态，随后连续保留状态。初始朝向由测试脚本设置，之后只有原 DNa02 左右差经 R20 固定量程产生转向。目标方向只用于训练标签和事后计分。空房间用相对初始正前方的偏差检查漂移。

## 旧权重的交叉对照

[R24 逐步记录](../runs/r24-static/game-r24-round02/report.json)中，右侧目标第一步收到左转指令，实际左转 1.45°。居中也左转 1.40°。左侧第一步正确，第二步就反向。把转向符号全部翻转无法解决居中漂移。

固定 R24 第二轮权重，每张图从重置状态重复输入八次，不执行动作。正数为左转。下表是[第八步的命令](../runs/r25-cross/report.json)。

| 画面 | 右约 12° | 居中 | 左约 12° |
| --- | ---: | ---: | ---: |
| 绿色墙板，正面 | +0.141 | −0.060 | −0.098 |
| 绿色墙板，全景 | +0.313 | +0.101 | −0.117 |
| 静止敌人，正面 | −0.183 | +0.120 | +0.093 |
| 静止敌人，全景 | −0.186 | +0.069 | +0.055 |

这组结果把错误定位到动作执行之前。墙板即使不转动相机也会诱发反向，敌人的左右方向在两种视野下均正确，但中心有偏置。两类目标同时改变了亮度、大小、形状和距离，还不能单独归因于颜色。旧权重在[正面敌人短测](../runs/r25-control/report.json)中也能从左右约 12° 对准，未做同长度的优劣比较。

## 训练与复测

从原脑图开始，调整 960 条已有 central/VP 到 DNa02 的突触增益，限制在 0.1 到 4 倍，保留符号。使用距离 160 的空场、居中和左右 2、4、8、10、15、18、24 度。左右 6、12、21 度不参与拟合，但用于挑选方案。训练在固定图上联合约束第 1、2、3、4、5、8、12、16 步。期望命令为 8 × tanh(角度 / 8) / 60，空场、居中为零。冻结上游活动，保留输出自身的衰减累积，使用局部近似拟合，最终在完整循环网实测。微调从相同缓存重新拟合，提高中心和后期 ±2° 样本的权重。772 条增益达到上下限，需警惕过拟合。

[固定图回放](../runs/r25-fine-replay/report.json)的六个侧向场景各八步均方向正确。[实机验收](../runs/r25-fine-game/report.json)每个起点一次，共 40 步。角度为引擎实测值。达标步是从该步起直至结束始终保持在 ±2° 内的第一步。

| 初始误差 | 最终误差 | 末五步最大绝对误差 | 达标步 |
| ---: | ---: | ---: | ---: |
| −12.00° | −0.96° | 0.96° | 10 |
| +12.90° | +0.20° | 0.20° | 15 |
| +0.16° | +0.17° | 0.17° | 1 |
| −6.03° | +0.63° | 1.64° | 7 |
| +5.97° | +0.70° | 1.71° | 5 |
| −21.94° | +0.52° | 0.52° | 25 |
| +20.99° | +0.02° | 0.02° | 30 |

空房间 40 步实际转角为零。允许小幅摆动。单目标突出于纯灰背景，尚未验证能拒绝非敌人干扰物。没有改动默认游戏控制入口或覆盖旧权重。

## 新距离复测

固定最终权重后，改用距离 200 和未参与训练的左右约 9°，每场 40 步。[实机记录](../runs/r25-novel/report.json)显示右侧从 −9.00° 到 −0.15°，居中从 +0.02° 到 +1.02°，两者通过。左侧从 +9.92° 到 +3.38° 后停住，未通过。下一轮应覆盖多个视角大小和距离，加入同样显眼的非敌人、敌人与干扰物同屏的左右互换场景，另留一个新距离和新房间做盲测。

## 复现

在项目根目录逐行执行。输出目录必须是新路径。仅需复测时可直接使用 runs/r25-fine/fine.npz。

~~~powershell
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B scripts/static_enemy.py capture runs/recheck-data
& $py -B scripts/static_enemy.py train runs/recheck-fit --data runs/recheck-data/data.npz
& $py -B scripts/static_enemy.py refine runs/recheck-fine --data runs/recheck-fit
& $py -B scripts/static_enemy.py replay runs/recheck-still --data runs/recheck-data/data.npz --checkpoint runs/recheck-fine/fine.npz
& $py -B scripts/static_enemy.py test runs/recheck-game --checkpoint runs/recheck-fine/fine.npz
& $py -B scripts/static_enemy.py test runs/recheck-far --checkpoint runs/recheck-fine/fine.npz --distance 200 --starts -9 9 0
& $py -B scripts/static_enemy.py diagnose runs/recheck-cross --checkpoint runs/r24-static-refinement-20261217-venv/round_02_edges.npz
~~~
