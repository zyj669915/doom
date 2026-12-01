# 历史主张复核

证据分级为 **E1** 本次新测并保留 trace、**E2** 可定位源码或本地机器证据、**E3** 历史原始或聚合记录、**E4** 历史解释或文献外推。实验主张只在有相应控制的范围内成立。

| 历史主张 | 复核 | 证据与缺口 |
|---|---|---|
| 实际运行用 166,700 节点、25,582,938 边、124,177,617 contacts，不去弱边和自连 | PASS，限定 retained nodes | E1 `asset_audit.json`、`csr_check.json`。现用 NPZ 与上游历史 hash 不同，时间/原因 UNVERIFIED。官方原表范围和门槛见 `inventory.md`，官方边 hash 未重算 |
| 两个 Doomfly 路径等同 | FAIL | E2 `runtime-head.txt`、`upstream-head.txt` 与状态证据。HEAD 相同，运行根有解释器、配置和数据以及三项跟踪修改，上游是干净参考 |
| 文档 `LIVE_LOOP.md:72–78` 的 CLI 默认 100 ms 及 `--viewport` | FAIL | E2 `live-help.log`、`code/live/loop.py:175–191`。CLI 默认约 285.714 ms，Python `run` 默认 100 ms，视口在 Retina 对象选择，未暴露 CLI |
| `LIVE_LOOP.md:24` 与 `docs/01-实质进度.md:230–242` 将 20 写作运行光增益 | FAIL | E1/E2 `loop.py:131–132`、`brain.py:43–48`、`visual_control.py:53–60`。live 给向量覆盖标量，历史刺激脚本显式乘 20。历史标称值不能外推入实时运行 |
| `input_selftest.json` 四项通过且左右归一约 1.905，亮条峰值按采样区前后移动 | PASS，限定输入工程自检 | E3 `input_selftest.json` 的 symmetry/coverage/direction/linearity。1,309/2,048 格没有对应细胞，采样点对称不验证眼别或在体视角。E1 此次测出 `rootSide` 与 uv 分类不一致 229/3,335 |
| `visual_control.json` 支持静态左/右条 readout 分离 | PASS，限定历史原条件 | E3 raw checks turn 左−右 −3.83，DNp20 差的差 +38.3 Hz。灰黑 turn 差 0.41 未过自设 >0.5，forward [3.62, 4.15, 3.62, 3.93] 未过单调，attack 为 0。报告标 cluster，而当前脚本构造 `Retina(z["uv"])` 默认 lattice，并复用脑与 readout 跨条件（`visual_control.py:53–79,106`）。历史脚本版本、跨条件 carryover 和移动方向选择性 UNVERIFIED |
| `propagation_diagnosis.md:9–28` 的“活跃细胞数” | E3 早期统计实际为 spiking | 亮屏至少一次放电为 visual_projection 4/9,201、descending 4/1,314、vnc_intrinsic 2/13,161、vnc_motor 0/708。后段 `active_flag` 或早期 10,472→94,291 表示曾入求解集合。E1 当前右移原增益下 R1–R6 3,335 active / 0 spiking，vnc_intrinsic 798 active / 0 spiking。两者有不同分母和时间窗 |
| `REPORT_2026-11-24.md:34–44` 的未入集注入无效，MN9 因此被弃 | 机制 PASS，具体历史记录 E3 | E1 `solver_trace.csv`，原 A 丢掉外驱动，也会冻结非静态初始 V/g。具体历史 MN9 原始逐步 trace 未保存，当前 MN9 不自主放电也不能由这个缺陷单独归因 |
| 历史 refractory 修复到 0.002 mV | PASS，限定生产 Numba 用例 | E2 上游 `tests/test_doom_reference.py:6–52` 的容限和两后端参数。E1 本轮覆盖更多初值、外驱动和时钟。C++ native 未执行或编译，双后端的历史测试是档案主张 |
| `STATUS.md`、`REPORT_2026-11-24.md:48–60`、三份摘要称 400 tic 是“满存活上限”且优势显著 | FAIL；pilot 原数复核 PASS | E3 `survival_baseline_combat.json` 的 `max_ticks=400`，zero 182/182/182、random 191/315/271、injected 400/400/400（均值 182/259/400），击杀均值 0/.67/2。E2 `survival_baseline.py:44–117,138` 的每臂重建 `Game`、同一缺省游戏 seed、脚本截断、提前终止信息不落盘，Doom `game.py:42` combat 无内置 timeout。到达评估 400 上限的记录视为行政截断，是否第 400 tic 同时死亡 UNVERIFIED。没有可报告的显著性/真实最长生存。三次注入的 spikes 与 kills 完全相同，名义 (n=3) 不等于三独立布局。由显式亮度注入驱动，缺常量动作+开火、动作重放、黑/乱序匹配臂 |
| forward/attack 真读出“闭合”，内部学习可启动 | FAIL | E3 `interface_verdict.md`、`visual_control.json`。E2 `readout.py:74–90,94–168` 的默认 forward 是 DNpe017_R 可有偏置输出、默认 attack 是 MN9，注入 forward/attack 共用 DNpe017。E1 smoke 有前进数值但两 tic 零攻击，重放黑屏也有固定转向/前进。原同时真读出的门禁保留 |
| `vnc_cpg_verification.md:31–43` 的 0.027→0.320、真 VNC 节律 | 前者 E3 固定点结果，节律 FAIL | E3 报告自己记录末窗 std=0.0006，`loop.py:119–129` 给亮度 seed，固定点门控。原始逐步仅有 smoke CSV，不足以复核全部矩阵和波形。本论 800 ms DNpe017 脉冲结果见 `pathway_verdict.md`，不是 CPG 或自主输出 |
| `REPORT_2026-11-24.md:63–68` 及 graded 判定将视觉投射层定为首断点，并唯一归因于统一 LIF | INVALID 作因果定位 | E3 低放电率汇总，缺层别 V/g/E/I、黑屏配对及列映射。E1 原入口首断为 R1–R6 阈下；20× 条件板层收到信号，Mi1/Tm3 阈下，T4/T5 零 spike。后一级的机制仍需区分生理动力学、有效符号和感觉时序 |
| 全脑 graded 发散到 7.36e15、钳制后饱和，故默认选全视觉 graded | 发散/饱和为 E3 历史摘要，原始轨迹 UNVERIFIED；唯一处方无因果证据 | `graded_attempt_verdict.md:24–56`。E2 `graded.py:31–67,79–93` 把图中已经有符号的 weight 再乘 pre sign，`graded_pathway_check.py` 和各入口须按实际数组分别审。钳制与复制 FlyVis 正则不等价 |
| 无 `predictedNt` 意味没有递质预测，3,718 意味 3,718 个完全没数据 | FAIL | E1 原注释与独立递质表的实际 schema 及 consensus join 在 `asset_audit.json`。后者有 `predicted_nt`、`ground_truth`、`consensus_nt` 等，3,718 是当前 fast sign 分类中的模糊或调制型节点。E2 `doom/transmitters.py:5–22` |
| 只有学习后才能检验真实拓扑，已有实验已证明拓扑无用 | 原正式项目流程 E2 保留，科学排他性 UNVERIFIED | `docs/03-项目目标.md:70–99` 的项目门禁。历史游戏比较不能推出其他刺激、任务和模型中冻结拓扑无效。提出冻结机制协议供负责人决定，实验尚未运行 |
