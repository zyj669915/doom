# R29 可见队色实验

R28 把切换阵营标志后画面完全相同的 DoomImp 判为敌人。本轮在独立 ViZDoom 实验地图里给友方角色设置蓝色调色板，使用同一个 DoomImp 的外形与动作定义，敌人保持原色。友方设定来自地图，识别器只能看 RGB。新地图自带队色，原来的地图没有变化。

保留 R28 的 1,713 条连接增益、扫描方式、样本相似度规则和判定阈值。仅更新非敌人样本库。用 172、190、230、235 四个距离的 124 张蓝色友军图，在每个友军中心附近取 21 个位置，新增 2,604 个神经响应样本。推理时没有读取阵营或坐标。R29 没有进一步训练全脑突触，没有接入转向和开火。

## 结果

同一组画面比较扩充前和扩充后的模型。每张只有友军的图要求不报敌，同屏要求报出正确敌人且水平误差不超过 2°。

| 数据 | 仅蓝色友军误报，前 → 后 | 敌友同屏通过，前 → 后 |
|---|---:|---:|
| [距离 210、218](../runs/r29-model/r29-test.json) | 14/21 → 0/21 | 18/18 → 18/18 |
| [距离 200，新角度](../runs/r29-model/r29-blind.json) | 7/14 → 0/14 | 12/12 → 12/12 |

30 个同屏样本最大水平误差 0.7451°。R28 的五组 513 张标准测试全部复验通过。蓝色队服只验证了 DoomImp，未覆盖其他同种友军或真实联机。无队色时，同一外观切换成友军的 [21 张对照](../runs/r29-model/identity-control.json)仍全部误报。若混合计算这两组同种友军单独出现的情况，误报为 21/56。仅凭相同像素无法判断隐藏的阵营。

## 复现

项目根目录执行。使用新输出目录，保留原有结果。视频为实际游戏静帧加事后标注。

~~~powershell
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$env:OPENBLAS_NUM_THREADS = '3'
& $py -B scripts/team_uniform.py runs/retrain29 --train
& $py -B scripts/train_uniform.py runs/check29 --extend runs/retrain29 --check runs/r29-test --regression
& $py -B scripts/train_uniform.py runs/check29 --check runs/r29-blind
& $py -B scripts/roster_exam.py runs/check29 --control runs/r28-hold-flat runs/r28-hold-room runs/r28-hold-fresh
python -B scripts/render_uniform.py runs/check29 runs/check29/replay.mp4
~~~

[新样本库和模型](../runs/r29-model/vision.npz) · [静态回放](../runs/r29-model/R29-team.mp4)
