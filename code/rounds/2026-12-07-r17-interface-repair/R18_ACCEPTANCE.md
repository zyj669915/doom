# R18 真实游戏闭环专项验收（2026-12-07）

## 本次实际状态：BLOCKED（真实引擎未启动）

本次在 `Get-Process -Name vizdoom` 未发现可见进程后，通过同一 Python 环境、正式 `Arena(Layout(..., target=False))` 进行非战斗预检。`game.init()` 返回 `Failed to create message queues: 拒绝访问。`，退出码 1。没有删除 IPC 文件、修改权限或再次尝试绕开拒绝访问。另一次 `actual_probe_now/report.json` 的 COMPLETE 仍然有效，但其 `visual_model=original`，不能算 R18 的实测。

本轮仅新增验收脚本、分析器、预检与本说明；没有改神经网络源代码、解码器、标定、权重、默认运行入口，没有使用历史 trained readout，也没有进行训练。屏蔽 T4/T5 与切边只发生于各独立对照运行实例，不写入模型文件。

## 实验设计

1. `r18_acceptance.py` 显式选择 `NamedRuntime` 或 `GradedT4T5Runtime`，检查真实对象类型，不允许回退。保存执行入口、Python、图及全部编译数组、视叶资产、校准、眼几何、代码、游戏 WAD 的 SHA256；每个试次保存初始完整主网络状态哈希、候选 graded 初始状态哈希、真实位姿、地图哈希。
2. 视动实验：在实际 Doom 生成环形周期条纹墙（30° 周期），从同一位置采集 18 张真实相机视角。以实际重投影的方式生成等效旋转光流，不用合成正弦图像替代引擎渲染。控制时序为 0.05 模型秒；默认 30、120°/s，分别移动 1.5、6°/帧，小于 15° 半周期。实际采样图像的主周期相位必须通过独立水平射线测量；失败即中止。这里是实际 Doom 数据的开环光流回放，**不是** 引擎内部实时动画，也不能把引擎实际 tic 与 0.05 模型秒混为一谈。每个试次动作由具名运行时输出至独立真实 Arena。静止参考逐相位保留，不用基线相减控制动作。
3. biological 与 BCI 独立运行，记录原始活动、解码、提交命令及实际动作。游戏事件不提交，仅记录（非战斗专项）。BCI 未定义后退通道；若无自主后退，不强制给动作。
4. 匹配的左侧静态目标场景：原模型正常、候选正常、冻结、禁止动作、静默 T4/T5、切断神经连接；候选另有遮蔽对照。原模型和候选独立初始化。记录真实观测与实际送入网络的观测；扫描前后及执行前后都记录位姿。静默试次仅将候选 T4/T5 传入主网的状态逐子步置零；切边同时禁用主网 `W@h`、独立 graded W 及接口信号。新观测和活动差异按时间顺序对比，不能把冻结后活动自动判作失败，也不由任意非零差异自动判作因果通过。
5. 自由探索、静态左右目标、简单障碍物均有基线，记录真实轨迹、运动速度（每控制步与每动作 tic）、静止比例、实际前后左右动作，及请求位移明显大而实际位移小的阻塞步数。阻塞步数是碰撞代理指标，不冒充接触传感器的实测碰撞事件。

默认 3 初始相位、2 种速度、左右与各相位静止，共 60 个光流试次；行为及因果实验 26 个试次；每试次 40 步。结果文件逐臂独立写入。`COMPLETE_DATA_COLLECTION` 只代表程序完成收集，**不是能力通过**。

## 已完成的离线准备

- `r18_acceptance_precheck.py`：条纹地图 WAD 二进制结构、旋转几何、分析器导入、实际两个 runtime 类型，两模式的主网络初始状态一致，以及干预验证。没有启动或模拟 Doom。
- 28 个神经元组，其中 T4/T5 13,580 个真实节点。逐细胞活动、原始 graded 及中性参考活动均有独立记录路径。
- `r18_acceptance_frozen_manifest/provenance.json`：仅准备阶段的全文件哈希，不能证明真实游戏已经运行。
- 离线均匀 0.5 RGB（不是当前 96/255 静息基线）下，候选 biological 的首个转向命令达到 -1；因此须在真实条纹静止对照里检查亮度偏置、饱和和静息行为。没有因此修改标定。

## 在已成功运行 ViZDoom 的终端执行

```powershell
$py = 'D:\fly\doomfly\.venv-neural\Scripts\python.exe'
$r = 'D:\doom\code\rounds\2026-12-07-r17-interface-repair'
& $py -B "$r/r18_acceptance_precheck.py"
& $py -B "$r/r18_acceptance.py" --output "$r/r18_actual_optics" --suite optics 2>&1 | Tee-Object "$r/r18_actual_optics.log"
& $py -B "$r/r18_acceptance_analyze.py" "$r/r18_actual_optics"
& $py -B "$r/r18_acceptance.py" --output "$r/r18_actual_behavior" --suite behavior 2>&1 | Tee-Object "$r/r18_actual_behavior.log"
& $py -B "$r/r18_acceptance_analyze.py" "$r/r18_actual_behavior"
```

串行执行且必须使用未存在的输出目录。若任一试次引擎拒绝访问，立即停止，不自动清理其他进程的文件；报告明确标记 BLOCKED_OR_FAILED。各试次 `raw.npz`、`report.json`、`actual_camera.gif`；分析输出 `analysis/comparison.json`、逐层活动曲线和原模型/候选比较图。GIF 是真实游戏相机逐控制步画面，不是等速录像，光流回放的原始 18 张图及相位文件另存。未实际采集，故本次不提供虚构 GIF、曲线或轨迹。

## 当前五项验收结论

| 问题 | 当前状态 |
|---|---|
| R18 是否真实运行而非回退 | 离线运行类型验证通过；本次真实 Doom 未启动，未验证 |
| 视觉运动方向能否正确产生和传递 | 既有离线结果改善，真实渲染光流未测 |
| 神经信号能否产生对应实际运动 | 既有 original 报告证实真实运动，候选未测 |
| 运动造成的新观测是否改变后续活动 | 未测，不能判定 |
| 是否具备进入游戏学习阶段的条件 | 暂未通过本轮验收 |
