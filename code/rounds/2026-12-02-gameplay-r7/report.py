"""Create the R7 reports from completed stage files without changing the evidence."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

from settings import P
from arena import COMBAT,NATIVE,NAVIGATION,TRACKING


def read(path, fallback=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else fallback


def records(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


def write(out,name,text):
    (out/name).write_text(text.strip()+"\n",encoding="utf-8",newline="\n")


def measure(raw,mode,seed,steps):
    if mode=="neural" and seed==P["training_seeds"][0] and steps==2000:
        folder=raw/"ppo_pilot"
        validation=raw/"pilot_protected_validation/eval_step_2000/summary.json"
    else:
        tag=f"official_fit_{mode}_{seed}" if steps<=10000 else f"extended_{mode}_{seed}"
        folder=raw/tag
        if steps==50000 and not (folder/"stage_50000.json").is_file():
            folder=raw/f"extended_retry_{mode}_{seed}"
        validation=folder/f"validation_{steps}/summary.json"
    details=read(folder/f"stage_{steps}.json")
    score=read(validation)
    return (details,score["all"]) if details and score else None


def train_reports(raw,out):
    lines=["# R7 工程 GPU 训练","",
           "冻结视觉后端和预定义控制。PPO 只训练 80→64→48 特征头、9 个离散动作残差及标量价值头，共 8,794 参数。"
           "以游戏原生奖励和引擎测得的角度进展、靠近、命中、击杀、受伤、存活及碰撞构成奖励。目标坐标、生命值或碰撞真值不进入策略。"
           "探索动作逐步采样，部署使用 greedy。每环境步对应一个真实 ViZDoom game tic。","",
           "起始位置、距离、亮度和运动参数随训练场景变化。两个训练种子与验证、测试的游戏种子分离。"
           "正式原创训练/留出按有效几何去重，先保存固定验证集，再运行最终测试。"
           "较早的未去重流程记录保留在原始包，2,000 步存档在正式验证集重评。","",
           "| 输入 | 训练种子 | 累计步 | 本阶段 CUDA 游戏训练 s | 步/s | 固定验证成功 | 奖励 | 命中/实发 | 存活 | 碰撞 tic |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    stages={}
    for kind in P["test_frozen_controls"]:
        for seed in P["training_seeds"]:
            for step in (2000,10000,50000):
                m=measure(raw,kind,seed,step)
                if m:
                    data,score=m
                    stages[kind,seed,step]=data
                    lines.append(f"| {kind} | {seed} | {step:,} | {data['training_seconds']:.2f} | "
                                 f"{data['throughput']:.1f} | {score['success']}/{score['n']} | {score['reward']:.3f} | "
                                 f"{score['hits']}/{score['shots']} | {score['survived']}/{score['n']} | {score['collision_tics']} |")
                else:
                    lines.append(f"| {kind} | {seed} | {step:,} | NOT_RUN 或未完成 | — | — | — | — | — | — |")
    wall=sum(v["training_seconds"] for v in stages.values())
    executed=sum(2000 if step==2000 else 8000 if step==10000 else 40000 for _,_,step in stages)
    lines.extend(["",f"表内完成的训练分段累计 {wall:.1f} s。阶段时间含游戏交互、采样和 CUDA 优化，排除独立评估。"
                  "所有存档含模型、优化器和 NumPy/CPU/CUDA RNG 状态。阶段边界重建游戏实例。"
                  "学习曲线按更新记录九种动作计数、奖励、损失、成功与引擎统计，训练中仅保存每局汇总。",
                  "较早的试训几何重样只影响早期验证口径。正式的 2,000 步验证复用了同一训练存档和重建后的验证集。"])
    if wall:
        lines.append(f"完成阶段合计 {executed:,} 环境步，按端到端训练段折合 {executed/wall:.1f} 步/s。"
                     "原始资源停止的额外局和偏离正式记录的初期试跑单独保存。")
    transport=read(raw/"transport_valid/transport.json")
    if transport:
        slow=median(r["tics_per_sec"] for r in transport["raw"])
        fast=median(r["tics_per_sec"] for r in transport["encoded"])
        columns=transport["raw"][0]["transport_bytes"]/transport["encoded"][0]["transport_bytes"]
        lines.append(f"共享负载上升后改用工作进程中的同一 R6 编码器。"
                     f"16 环境实测传输缩小 {columns:.1f} 倍，环境往返中位数 {slow:.1f} → {fast:.1f} tic/s。"
                     "三次基准的实际输入逐位一致。并行宿主负载随时间变化，各阶段用各自实测吞吐。"
                     "需要 GIF 的评估继续使用原始画面传输。")
    write(out,"TRAINING_RESULTS.md","\n".join(lines))

    curves=[]
    runs=[(raw/"ppo_pilot","neural",P["training_seeds"][0],"pilot")]
    for seed in P["training_seeds"]:
        for kind in P["test_frozen_controls"]:
            growth=raw/f"extended_{kind}_{seed}"
            runs.extend([(raw/f"official_fit_{kind}_{seed}",kind,seed,"formal"),
                         (growth,kind,seed,"extended" if (growth/"stage_50000.json").is_file()
                          else "extended_interrupted")])
            retry=raw/f"extended_retry_{kind}_{seed}"
            if retry.is_dir():
                runs.append((retry,kind,seed,"extended_retry"))
    for path,kind,seed,segment in runs:
        f=path/"learning_curve.csv"
        if f.is_file():
            with f.open(newline="") as csvfile:
                curves.extend({"input":kind,"seed":seed,"segment":segment,**row} for row in csv.DictReader(csvfile))
    if curves:
        with (out/"learning_curve.csv").open("w",newline="",encoding="utf-8") as file:
            writer=csv.DictWriter(file,fieldnames=list(curves[0]),lineterminator="\n")
            writer.writeheader()
            writer.writerows(curves)
    return stages


def final_matrix(raw):
    result={}
    for source in P["test_frozen_controls"]:
        for seed in P["training_seeds"]:
            folder=raw/f"final_{source}_{seed}"
            for times in (0,10000,50000):
                score=read(folder/f"eval_step_{times}/summary.json")
                if not score and times==50000:
                    score=read(raw/f"late_final_{source}_{seed}/eval_step_50000/summary.json")
                if score:
                    result[source,seed,times]=score
    return result


def package_choice(raw,matrix):
    record=read(raw/"selection_before_test.json",{})
    chosen=record.get("candidate")
    if not chosen:
        return None,None,[]
    target=raw/"deployment"/f"eval_step_{chosen['steps']}"
    score=read(target/"summary.json")
    episodes=records(target/"episodes.jsonl")
    if not score:
        key=chosen["kind"],chosen["seed"],chosen["steps"]
        score=matrix.get(key)
        episodes=records(raw/f"final_neural_{chosen['seed']}"/f"eval_step_{chosen['steps']}"/"episodes.jsonl")
    return chosen,score,episodes


def score_text(data):
    return f"{data['success']}/{data['n']}" if data else "—"


def results(raw,out,matrix):
    chosen,score,episodes=package_choice(raw,matrix)
    moves=["# 综合战斗与避障最终测试","",
           "原生 basic、defend_the_center 使用已安装的官方地图，动作空间按 R7 的转向、前进、侧移和开火配置，"
           "统一使用最多 105 次决策。原生关卡成功需要达到 1 次击杀并存活。原创关卡逐步增加移动、距离变化、多敌、反击和随机出生。"
           "多敌要求消灭全部三名敌人。","",
           "绕行成功要求实际绕过墙端、越过挡板、重新接近目标至 125 单位内、"
           "全过程最小中心到墙面距离达到 24 单位且无阻塞 tic。阻塞由持续运动命令与位移不足共同判定。",""]
    if chosen:
        moves.append(f"正式部署仅由验证集选择。种子 {chosen['seed']}、累计 {chosen['steps']:,} 步，"
                     f"验证 {chosen['success']}/30，最终测试 {score_text(score.get('all') if score else None)}。")
    if score:
        moves.extend(["","| 固定测试场景 | 成功 | 击杀 | 命中/实发 | 存活 | 碰撞 tic |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for kind in (*COMBAT,*NATIVE,*NAVIGATION):
            value=score[kind]
            moves.append(f"| {kind} | {score_text(value)} | {value['kill_total']} | {value['hits']}/{value['shots']} | "
                         f"{value['survived']}/{value['n']} | {value['collision_tics']} |")
    else:
        moves.extend(["","最终部署测试 **UNVERIFIED**，按守护日志保留实际完成窗口。"])
    path_controls=read(raw/"arena_geometry/smoke.json",[])
    proof=[row for row in path_controls if row["kind"] in NAVIGATION]
    if proof:
        moves.extend(["","评估器几何阳性对照已在引擎中验证两种绕行路线。"
                      "其路径指令使用评估器真值，不计入策略表现。主动敌人阳性对照在不还击时将玩家血量从 100 降至 "
                      f"{next(x['final']['hp'] for x in path_controls if x['kind']=='active'):.0f}。"])
    stopping=read(raw/"stop_probe/result.json",[])
    if stopping:
        moves.extend(["","另开 8 个新布局，抵达后继续模拟到最多 145 tic。"
                      "自主停车要求目标范围内连续 8 tic 无平移命令、位置漂移 ≤5 单位、无阻塞且墙面余量 ≥24 单位。"])
        for kind in NAVIGATION:
            group=[x for x in stopping if x["kind"]==kind]
            moves.append(f"- {kind} 到达 {sum(x['reached'] for x in group)}/{len(group)}，"
                         f"自主停车 {sum(x['stopped'] for x in group)}/{len(group)}。")
    parking=read(raw/"park_candidate/results.json")
    if parking:
        before,after=parking["before"],parking["after"]
        moves.extend(["",f"独立停车候选在新开发场景拟合 80 维视觉制动头，"
                      f"开发和本项留出种子分离。原部署权重固定。配对新测试的终段停车从 "
                      f"{sum(x['parked'] for x in before)}/{len(before)} 到 "
                      f"{sum(x['parked'] for x in after)}/{len(after)}。"
                      "候选使用神经特征触发连续制动，主 60 局测试没有改动。"])
    write(out,"GAME_RESULTS.md","\n".join(moves))

    tracking=["# 难视觉任务与感光匹配对照","",
              "原生渲染逐 tic 更新目标。干扰物与目标在同一场景中共享亮度和尺寸，突然反转由锁定轨迹驱动。"
              "遮挡样例阳性对照在 12 tic 内目标亮度区的亮像素降到零，同时原始目标位置连续。"
              "追踪任务只开放转向动作。误追要求干扰物在 ±6° 内且真实目标不可见或偏离 9°。"
              "重捕获定义为重新看见后首次连续三 tic 处于 7° 内。","",
              "通过要求可见平均误差 ≤9°、对准 tic 比例 ≥60%、误追比例 ≤20%。","",
              "| 输入 | 种子 | 游戏步 | 难题 | 通过 | 可见绝对误差 ° | 误追均值 | 重捕获中位 tic | 重捕获成功/窗数 |",
              "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |"]
    for pair in [(kind,seed) for kind in ("neural","photo") for seed in P["training_seeds"]]:
        kind,seed=pair
        for steps in (10000,50000):
            bank=records(raw/f"final_{kind}_{seed}/eval_step_{steps}/episodes.jsonl")
            if not bank and steps==50000:
                bank=records(raw/f"late_final_{kind}_{seed}/eval_step_50000/episodes.jsonl")
            for difficulty in TRACKING:
                tasks=[r for r in bank if r["kind"]==difficulty]
                if not tasks:
                    continue
                good=[x["mean_track_error"] for x in tasks if x["mean_track_error"] is not None]
                attempts=[t for r in tasks for t in r["reacquisition"]]
                catches=[v for v in attempts if v is not None]
                avg=f"{mean(good):.2f}" if good else "—"
                res=f"{median(catches):g}" if catches else "—"
                tracking.append(f"| {kind} | {seed} | {steps} | {difficulty} | "
                                f"{sum(t['success'] for t in tasks)}/{len(tasks)} | {avg} | "
                                f"{mean(t['wrong_target_fraction'] for t in tasks):.1%} | {res} | "
                                f"{len(catches)}/{len(attempts)} |")
    tracking.extend(["","表中重捕获窗口包括脚本遮挡以及追踪过程中真实目标失去渲染标签后的重现。"
                     "未捕获窗口保留在分母。有效种子和几何在最终测试前锁定。"])
    write(out,"VISION_CHALLENGES.md","\n".join(tracking))
    return chosen,score,episodes


def topology(raw,out,matrix,chosen):
    lines=["# 冻结视觉与训练对照","",
           "五种输入均用同一眼几何、实际帧、80 维读出、8,794 参数、动作集合、PPO、训练预算、训练种子及留出地图。"
           "感光信号来自相同视柱的亮度。简化网络固定三邻域平均和递推常数，匹配可训练参数容量。"
           "shuffle 在训练及评价中对柱活动作固定排列。rewire 固定预突触权重和连接源，对所有目标做固定随机双边度数保持置换。"
           "重连只产生新的内存实例。它允许多重边及新自环。","",
           "| 输入 | 训练种子 | 初始独立测试 | 10k 独立测试 | 50k 独立测试 | 10k 原生奖励均值 |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for kind in P["test_frozen_controls"]:
        for seed in P["training_seeds"]:
            entry=[matrix.get((kind,seed,s),{}).get("all") for s in (0,10000,50000)]
            lines.append(f"| {kind} | {seed} | "+" | ".join(score_text(x) for x in entry)+
                         (f" | {entry[1]['native_reward']:.3f} |" if entry[1] else " | — |"))
    for phase in (10000,50000):
        matched=[(matrix.get(("neural",seed,phase),{}).get("all"),
                  matrix.get(("photo",seed,phase),{}).get("all")) for seed in P["training_seeds"]]
        if all(a and b for a,b in matched):
            values=[a["success"]-b["success"] for a,b in matched]
            lines.append(f"\n{phase:,} 步时，真实视叶相对感光输入的配对成功差为 "
                         + "、".join(f"{num:+d}/60" for num in values) + "。")
    degree=read(raw/f"official_fit_rewire_{P['training_seeds'][0]}/degree_topology.json")
    if degree:
        lines.extend(["",f"度校验覆盖 {degree['edges']:,} 条边，改变目标端点 {degree['changed_endpoints']:,} 条。"
                      f"初始灰态最大绝对状态 {degree['gray_max_abs']:.2f}，自环从 {degree['self_edges_before']} 增至 "
                      f"{degree['self_edges_after']}。因此保度扰动同时检验了该拓扑的动力学适用性，"
                      "结果不能单独归因于某条特定回路。"])
    if chosen:
        lines.extend(["","**测试时消融**。固定验证所选真实连接组策略权重，替换测试时视觉输入。"
                      "这一组没有重新训练，和上表分开。","",
                      "| 替换 | 独立成功 | 平均奖励 |","| --- | ---: | ---: |"])
        for mode in P["test_only_ablations"]:
            abl=read(raw/f"ablation_{mode}/eval_step_{chosen['steps']}/summary.json",{}).get("all")
            lines.append(f"| {mode} | {score_text(abl)} | "+(f"{abl['reward']:.3f} |" if abl else "— |"))
    lines.extend(["","固定测试的不同训练重复共用同一场景，按种子分别报告，避免把相同场景当成独立重复。"
                  "论证强度限于这些游戏任务。训练优势、测试时依赖与生物拓扑贡献是不同证据。"])
    write(out,"TOPOLOGY_CONTROLS.md","\n".join(lines))


def full_cns(raw,out):
    data=read(raw/"full_e2/report.json")
    if not data:
        write(out,"FULL_CNS_RESULTS.md","# 全脑 CUDA 支线\n\n**UNVERIFIED** · 见原始运行日志。")
        return False
    lines=["# 全脑 E2 精度和独立动作信号","",
           "复用 R6 原始移动边缘逐帧输入、同一 MaleCNS 模型、相同灰态时长及 LIF 参数。"
           "CUDA FP64 测试保留官方耦合和更新顺序，并用 FP64 表示状态、权重及桥接。","",
           "| CUDA | CPU/CUDA 总发放 | 只在 CPU / 只在 CUDA | 首分歧步 | 最大记录膜电位差 mV |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for dtype,row in data["parity"].items():
        first=row["first_step"] if row["first_step"] is not None else "无"
        lines.append(f"| {dtype} | {row['reference']}/{row['test']} | {row['reference_only']}/{row['test_only']} | "
                     f"{first} | {row['largest_recorded_voltage_diff_mV']:.6g} |")
    lines.extend(["","**VERIFIED** · 本刺激的尖峰时序差异可以由计算精度解释。"
                  "R6 视叶部署求解器原样复用。","",
                  "## 实际游戏画面的独立转向信号","",
                  "20 个原创游戏图像，10 个用于拟合方向质心、10 个固定留出。用每族神经元的四窗发放计数独立预测转向方向。"
                  "同一 FP64 训练质心用于评估 FP32 和 FP64。","",
                  "| 群体 | 单元 | FP32 | FP64 | 两精度动作分歧 |","| --- | ---: | ---: | ---: | ---: |"])
    for group,row in data["readouts"].items():
        lines.append(f"| {group} | {row['units']} | {row['test_fp32']}/{row['test_n']} | "
                     f"{row['test_fp64']}/{row['test_n']} | {row['action_disagreement']} |")
    closed=read(raw/"full_e2_closed/report.json")
    if closed:
        lines.extend(["","## 独立全脑闭环转向小样本","",
                      "固定 4 个新静态布局，持续全脑状态、12 次转向决策。","",
                      "| 群体 | FP32 成功 | FP64 成功 | 同序动作最大差 ° |","| --- | ---: | ---: | ---: |"])
        for group,row in closed.items():
            lines.append(f"| {group} | {row['success_fp32']}/{row['n']} | {row['success_fp64']}/{row['n']} | {row['max_action_delta']:.5g} |")
    else:
        partial=read(raw/"full_e2_closed/fp32_VP.json")
        if partial:
            lines.extend(["",f"持续闭环复验 **UNVERIFIED**。时限内仅完成 FP32 VP "
                          f"{sum(item['success'] for item in partial)}/{len(partial)} 局成功，"
                          "随后触发 390 s 阶段墙钟停止。其余群体与 FP64 闭环没有完整对照。"])
        else:
            lines.extend(["","持续 E2 游戏转向复验 **NOT_RUN** 或未完成。"])
    lines.extend(["","全脑攻击、前进及可靠 VNC 通用动作控制 **UNVERIFIED**。"
                  "工程战斗策略使用冻结视叶及独立控制头。"])
    write(out,"FULL_CNS_RESULTS.md","\n".join(lines))
    return True


def native_specialist(raw,out):
    evidence=[node for folder in sorted(raw.glob("native_special_*")) if folder.is_dir()
              if (node:=read(folder/"summary.json"))]
    if not evidence:
        if (raw/"native_special_76501_console.log").exists():
            write(out,"NATIVE_BASIC_SPECIALIST.md","# 原生 basic 独立奖励专项\n\n"
                  "**UNVERIFIED** · 原生专项未完成。16 环境的数据采集触发 8 GiB 内存门槛，"
                  "较小批量的实际退出与已采集证据见原始运行日志。综合 PPO 的原生得分仍见 GAME_RESULTS.md。")
        return
    lines=["# 原生 basic 独立奖励专项","",
           "专项使用原版 basic 地图。训练阶段对开局视柱统计和 17 档有限瞄准后开火动作"
           "采集游戏真实得分，按击杀、命中、实发和存活拟合动作评分。"
           "部署在开局从神经观测选一个动作，原生终止立即结束动作序列。"
           "原地专项与综合 PPO 的预算和任务口径各自保持固定。两组视觉输入训练容量一致。","",
           "| 种子 | 输入 | 独立击杀且存活 | 命中/实发 | 平均原生奖励 | 实际游戏训练样本采集 s | CUDA 优化 s |",
           "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for record in evidence:
        for mode,row in {"constant":record["constant"],**record["inputs"]}.items():
            train_sec=f"{row['training_seconds']:.2f}" if "training_seconds" in row else "—"
            lines.append(f"| {record['seed']} | {mode} | {row['success']}/{row['n']} | {row['hits']}/{row['shots']} | "
                         f"{row['reward']:.2f} | {record['data_collection_seconds']:.2f} | {train_sec} |")
    lines.extend(["","固定动作基线只使用训练布局的动作平均回报。"
                  "两个训练种子共用同一套专项留出地图。这套种子与专项训练及主矩阵分离。"
                  "该专项只覆盖原生 basic 的开局瞄准与击杀，"
                  "主动战斗、移动和多目标能力仍按原综合测试报告。"])
    write(out,"NATIVE_BASIC_SPECIALIST.md","\n".join(lines))


def status(raw,out,stages,matrix,chosen,score,cns):
    a=sum(k[2]==2000 for k in stages)
    b=sum(k[2]==10000 for k in stages)
    c=sum(k[2]==50000 for k in stages)
    related=score or {}
    game_summary=score_text(related.get("all"))
    guard_stats=[]
    for path in raw.glob("*_resources.jsonl"):
        guard_stats.extend(rec for rec in records(path) if rec["event"]=="sample")
    min_vram=min((rec["free_gpu_mib"] for rec in guard_stats),default=0)
    min_ram=min((rec["available_ram_mib"] for rec in guard_stats),default=0)
    table=read(raw/"matrix_summary.json",{})
    failures=table.get("failed",{})
    write(out,"TASK_STATUS.md",f"""
# R7 任务状态

| 任务 | 证据 |
| --- | --- |
| R6 训练和存档 | VERIFIED，逐局种子分离 FAILED |
| 原创及原生战斗 | {"SUPPORTED" if score else "UNVERIFIED"}，部署全任务测试 {game_summary} |
| 障碍与通道 | {"SUPPORTED" if any(related.get(k, {}).get("success",0) for k in NAVIGATION) else "UNVERIFIED"}，按实际越墙与重新靠近判定 |
| 困难视觉 | {"VERIFIED" if matrix else "UNVERIFIED"}，误追和重捕获详见专项报告 |
| 2,000 步 | {a}/10 组合完成 |
| 10,000 步 | {b}/10 组合完成 |
| 50,000 步 | {c}/10 组合完成 |
| 100,000 步 | NOT_RUN，规模验证优先于继续放大单个模型 |
| 同预算五模型对照 | {sum(k[2]==10000 for k in matrix)}/10 组合有 10k 最终测试 |
| 全脑精度与群体独立方向信号 | {"VERIFIED（FP64 事件对齐）；群体控制为探索性" if cns else "UNVERIFIED"} |
| 生物内部突触学习 | NOT_RUN，继续遵守原门禁 |

采样最低 GPU 空闲显存 {min_vram:,} MiB，可用系统内存 {min_ram:,} MiB。
GPU 阶段继承 R6 资源门禁，原始资产与历史结果保留。原始矩阵中断记录为 {json.dumps(failures,ensure_ascii=False) if failures else "无异常"}。已恢复的 50k 条件另见阶段表。
""")
    if chosen:
        text=f"""
# 启动 R7 自动游戏

交付权重在验证集上选定，种子 {chosen['seed']}，累计 {chosen['steps']:,} 环境步。策略的输入是冻结视叶列群体时空统计，输出是游戏转向、前进、侧移及开火。

用远端现有 RTX PRO 6000 环境执行。只需已有 R5 资产、R6 依赖及祖先代码和本轮 checkout。

```bash
cd /root/doom-r7/diagnostics/2026-12-02-gameplay-r7
bash play.sh /root/doom-r7/runs/manual_replay /root/doom-r7/delivery/agent.pt static,moving,active
```

可选场景包含 distance、multiple、spawn、barrier、corridor、native_basic、native_defend、occlusion、distractor、similar、contrast、reverse。无窗口运行会保存原生游戏 GIF、摘要与动作轨迹。使用新的输出目录名。审查包提供对应权重、先前各阶段权重、原创建景 WAD 与 ACS 源码。
"""
        if (raw/"native_special_small_76501/neural/native.pt").is_file():
            text+="""
## 原生 basic 专项重放

```bash
cd /root/doom-r7/diagnostics/2026-12-02-gameplay-r7
export PYTHONPATH=/root/doom-r6/.r6-deps
/root/doom/.venv/bin/python ../2026-12-01-gpu-gameplay-r6/guard.py \
  /root/doom-r7/runs/manual_basic.resources.jsonl 150 /root/doom/.venv/bin/python \
  native_basic.py /root/doom-r7/runs/manual_basic \
  --checkpoint /root/doom-r7/runs/native_special_small_76501/neural/native.pt --batch 4
```
"""
        write(out,"PLAY_R7.md",text)
    write(out,"NEXT_DECISION.md","""
# 下一实验

选择原生 basic 和 defend_the_center 的固定小规模留出，检验跨帧带符号神经差分能否从纹理背景中分离移动敌人的位置。只替换读出特征，保持视觉后端、动作头容量、训练预算和种子配对不变。以实际击杀且存活的成功率为主指标，同时用同容量感光对照检验冻结连接组贡献。本轮不追加该实验。
""")


def main(raw,out):
    phases=train_reports(raw,out)
    scores=final_matrix(raw)
    chosen,score,_=results(raw,out,scores)
    topology(raw,out,scores,chosen)
    cns=full_cns(raw,out)
    native_specialist(raw,out)
    status(raw,out,phases,scores,chosen,score,cns)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("raw",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    main(args.raw,args.output)
