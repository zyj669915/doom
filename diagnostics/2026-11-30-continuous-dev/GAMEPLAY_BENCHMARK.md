# 冻结神经转向的 ViZDoom 基准

**VERIFIED（接口）**。两套关卡均有冻结脑产生的实时转向命令，来自 RGB→感光→MaleCNS→既有固定神经读出。只写转向轴。forward 和 attack 的记录属于 shadow，游戏不执行它们。使用原 ViZDoom 1.3.0 与独立研发副本，14 个动作 tic 为 0.4 游戏秒，脑时间 1.4 s，最后 3 个 tic 均 ≤4° 才记成功。位置角度仅用于评估。实际动作和可见目标轨迹随 run 保存。[basic 动作](runs/game_pilot/actions.csv) · [原创房间动作](runs/arena_verified/actions.csv)

## 包装场景 basic

只使用先验验证种子 41027/41037。41027 初始角差 10.92°，目标静止，7 臂有效。41037 初始 0.68°，低于 8° 的纳入下限，所有臂 **INELIGIBLE**。这一分支的异种子重放无对侧有效真实轨迹，因此其补零序列等价于零动作，不能算独立对照。有效种子真实网络 MAE **17.27°**，随机 **10.32°**，零动作 **10.92°**，真实末误差 **24.30°**，成功 0/1。[完整条件与截断](runs/game_pilot/game_summary.json)

## 原创高对比静态光标房间

使用程序生成的矩形 UDMF 房间和原生引擎渲染。首试在第 1 tic 开放时，执行器提交命令但人物仍在 spawn lock，smoke **FAILED**，没有打开验证种子。开发种子 40991 的正负动作在 14 tic 后实测约 −5.999°、+6.004°，已在独立副本修复场景启动顺序。随后固定场景、映射、评价规则，评估两个相反方向的光标位置，每臂共享 ±18.43° 的同一初始角差。两个场景和 7 臂均 VALID，到 14 tic 截断。[真机启动诊断](runs/arena_diagnostic/development_diagnosis.json) · [关卡方案](arena_plan.md)

|控制臂|种子 41047，右侧 MAE|种子 41057，左侧 MAE|
|---|---:|---:|
|冻结真实网络|11.32°|25.03°|
|零动作|18.43°|18.43°|
|幅度匹配随机|19.26°|17.88°|
|固定转向|10.94°|25.93°|
|异种子动作重放|11.84°|25.55°|
|黑屏|10.09°|26.78°|
|同型左右神经读出块乱序|19.40°|16.41°|

**FAILED（MVP-A 任务验收）**。真实网络在 41047 最后到 2.79°，却没有连续维持三步，黑屏同种子 MAE 更低。在 41057 真实网络使误差增至 32.81°，劣于零动作与随机。本轮真实网络成功 **0/2**，拿到了动态但偏侧的转向控制。控制的幅度和相关性不构成科学拓扑证据。命中、攻击、前进、杀敌、避障与综合生存对本关卡不适用。**MVP-B / Level 2–6 NOT_RUN**。[全部基线与定位轨迹](runs/arena_verified/game_summary.json) · [原始神经活动](runs/arena_verified/41047_real_neural.npz) · [真实运行 GIF](runs/arena_verified/41047_real.gif)

## 执行

运行隔离版的 `guard.py arena_verified`。守卫会使用独占新输出目录。复现请按 commands.txt 用一份新诊断副本。结果仍为 level 1 冻结原型。[运行命令](commands.txt) · [ViZDoom API](https://vizdoom.farama.org/main/api/cpp/doom_game/)
