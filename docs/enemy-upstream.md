# R27 静止敌人与箱子辨别

## 已通过的标准考场

从 [A 的 5/10](../runs/r27-game/report.json) 到 [B 的 9/10](../runs/r27-gameB/report.json)、[C 的 9/10](../runs/r27-gameC/report.json)，最后 [D 的 10/10](../runs/r27-gameD/report.json)。[实机回放](../runs/r27-gameD/Fly-ViZDoom-R27.mp4)按实际执行顺序保留全部 410 张游戏帧，每秒 10 步，首尾停留便于读数，并非实时推理速度。视频中间的短线表示画面中轴，曲线为事后评分。 

固定检查点 `runs/r27-c/half.npz`，SHA256 为 `8613a117c57b298578dda98aa52c4aab930289d20d4ed75f2409d2332b2d873b`。下表均为判分区间内最大绝对误差。场内有敌人看末五步，场内无敌人看全部四十步。每个组合跑一次。

| 标准考场，前方 160，横向 44 | 敌人或物体在左 | 敌人或物体在右 |
|---|---:|---:|
| 敌人与另一侧的箱子 | 0.6363° | 0.5594° |
| 砖墙背景，敌人与另一侧的箱子 | 0.8780° | 1.0099° |
| 只有敌人 | 0.4386° | 0.1162° |
| 只有箱子 | 1.0052° | 0.0000° |

灰色和砖墙空房间的实际转角都为 0°。箱子在左侧时有一次小幅转动，仍满足阈值。

## 未参与训练的距离

冻结 D 后，前方距离改为 180、横向偏移改为 49。[独立复测](../runs/r27-unseen/report.json)为 9/10。六个有敌人的场景全部通过，末五步最大偏差不超过 1.457°。两个空房间和只有左箱时没有转动。只有右箱时朝箱子转了 12.9254°，说明对干扰物的抑制仍受位置和大小影响。该组未用于更新权重。桌面视频只包含标准考场。两组共 820 张原始帧均已通过完整性与逐步角度检查。

## 哪一层还保留了类别信息

对 R26 双距离版本，在同一灰房间分别放一个静止敌人或一个箱子。同侧、同角度配对。每隔一帧取样，两个距离各 52 张，敌人和箱子各半。每张图从复位状态推进四步。对每组活动单独拟合带正则的线性分类器，在距离 160 上训练，换距离 230 测试。[原始结果](../runs/r27-probe.json)

| 可用于分类的信号 | 正确数 / 52 |
|---|---:|
| 复眼绿蓝通道 | 47 |
| T4/T5 | 36 |
| 视觉投射神经元 | 34 |
| 中央脑内在神经元 | 30 |
| 下行神经元 | 29 |
| 两枚 DNa02 | 29 |
| 两枚 DNa02 的差 | 28 |

类别在这些神经元群上越来越难线性读出。各群维度不同，且脑网包含并行路径和反馈，不能据此判断某一层丢掉了所有信息。分类器从未参与游戏控制。与 R26 的 104 张诊断相比，本轮子样本、读出正则和特征归一化不同。

## 从旧实机记录继续训练

基于 R26 双距离检查点已有的 960 条调整过的连接，继续训练 16,000 条上游已有突触。按到左右 DNa02 的两段路径权重差选择，限中央脑内在或视觉投射细胞作为上游来源。保留原符号，累计增益在 0.1 到 4 之间，浮点误差除外。两级局部导数近似保留上游细胞与输出的时间积分，忽略更长的反馈路径，并将输出处 tanh 的斜率近似为 1。每次重拟合重新运行完整循环网络，使用有界岭回归修正权重。训练标签是到目标的有符号偏角，无敌人时要求零转向。训练误差只作诊断，计分依据是引擎实测朝向。

- A 使用 R26 的渲染图片和实机轨迹，灰房间能定向，但纹理背景和无目标时的持续误转仍是问题。
- B 在 A 上用两次 R26 的实机轨迹重拟合。无目标画面从相同角度连续观察 20 步，加强后期抑制。砖墙左敌右箱仍有 2.0591° 残差。
- C 使用 B、距离 160 的定角渲染和 A 的实机轨迹再拟合。D 在同一轮更新中采用一半步长，以减小近中心过度修正。

训练与标准考场有重叠。标准考场用于开发和回归测试，不能证明识别任意类别、颜色或房间。实机初始偏角约 ±15.38°，只看当前 RGB 正面视图。使用原来的单点眼柱采样、R20 固定量程及左右 DNa02 差，保持神经状态，每场各 40 步。没有位置输入、外部分类器、自动瞄准或人为停车。角度仅在训练、评分、视频标注中使用。全程禁止前进和开火。

## 复现

项目根目录下使用 PowerShell。下列命令依赖本机已存 R26、R27 训练轨迹，使用新的输出目录。第一次执行 A 后把后续命令的父检查点指向新路径即可。原始数据采集方式见 [R26 实验](enemy-exam.md)。

~~~powershell
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B scripts/train_enemy_upstream.py runs/rebuild-A
& $py -B scripts/train_enemy_upstream.py runs/rebuild-B --base runs/rebuild-A/edges.npz --folders runs/r26-retest runs/r26-combined-game --ridge .000003 --penalty 120
& $py -B scripts/exam_enemy.py runs/rebuild-grid --collect --distance 160 --offset 44
& $py -B scripts/train_enemy_upstream.py runs/rebuild-C --base runs/rebuild-B/edges.npz --folders runs/rebuild-grid runs/r27-game --ridge .00001 --penalty 80
& $py -B scripts/train_enemy_upstream.py runs/rebuild-C --reuse --ridge .00001 --penalty 80 --rate .5 --name half
& $py -B scripts/exam_enemy.py runs/replay-D --checkpoint runs/r27-c/half.npz --cases roomL roomR roomEmpty boxL boxR singleL singleR left right empty
& $py -B scripts/exam_enemy.py runs/replay-far --checkpoint runs/r27-c/half.npz --distance 180 --offset 49
python -B scripts/verify_enemy_exam.py runs/replay-D runs/replay-far
python -B scripts/render_enemy_exam.py runs/replay-D runs/replay-D/replay.mp4
~~~

视频脚本使用本机 Anaconda 的 OpenCV、Pillow 和微软雅黑字体。脚本先检查所有项目是否通过，导出后逐帧解码核对尺寸和帧数。
