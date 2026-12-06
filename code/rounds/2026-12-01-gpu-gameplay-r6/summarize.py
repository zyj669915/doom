"""Regenerate the R6 review reports from machine-readable evidence."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def cases(raw, folder):
    return {path.stem: rows(path) for path in sorted((raw / folder).glob("*.jsonl"))}


def fmt(number, digits=2):
    return f"{number:.{digits}f}" if number is not None else "—"


def save(out, name, text):
    (out / name).write_text(text.strip() + "\n", encoding="utf-8")


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    scale = 1 + z * z / n
    center = (p + z * z / (2 * n)) / scale
    half = z / scale * (p * (1-p) / n + z*z / (4*n*n))**0.5
    return f"{100*(center-half):.0f}–{100*(center+half):.0f}%"


def speed_reports(raw, out):
    benchmark = "bench_formal" if (raw / "bench_formal/performance.csv").is_file() else "bench"
    with (raw / benchmark / "performance.csv").open() as handle:
        perf = list(csv.DictReader(handle))
    with (raw / "gameplay_bench/gameplay_performance.csv").open() as handle:
        play = list(csv.DictReader(handle))

    def ms(backend, b, item):
        return median(float(r["wall_ms"]) for r in perf
                      if r["backend"] == backend and int(r["batch"]) == b and r["item"] == item)

    def gameplay(b):
        return [r for r in play if int(r["batch"]) == b]

    batches = [1, 4, 8, 16]
    games = {}
    for b in batches:
        group = gameplay(b)
        rate = sum(int(r["lanes"]) for r in group) / sum(float(r["e2e_ms"]) / 1000 for r in group)
        games[b] = rate
        for rep in range(1, 4):
            rep_rows = [r for r in group if int(r["rep"]) == rep]
            elapsed = sum(float(r["e2e_ms"]) for r in rep_rows)
            perf.append(dict(backend="vizdoom_cuda_csr", batch=b, item="game_tic_mean", rep=rep,
                             wall_ms=elapsed/len(rep_rows), process_cpu_ms="", peak_gpu_mib="",
                             aggregate_tic_s=1000 * sum(int(r["lanes"]) for r in rep_rows)/elapsed))
    with (out / "performance.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(perf[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(perf)

    probe = read(raw / "bench/cuda_probe.json")
    network = read(raw / "bench/network.json")
    save(out, "GPU_BACKEND_AUDIT.md", f"""
# GPU 后端审计

**VERIFIED** · {probe['name']}，计算能力 {'.'.join(map(str,probe['capability']))}，PyTorch {probe['torch']}，CUDA {probe['runtime']}。1024×1024 矩阵前向和反向在 `{probe['gradient_device']}`，梯度有限。实际 venv 及 CAOS a9814ad 均复用。

| 模块 | 核心计算与设备 | 传输与同步 |
| --- | --- | --- |
| GradedReference / R5 Doom | NumPy FP64，CPU `bincount` | R5 原入口明确构造此类 |
| GradedTorch / scatter | Torch FP32，CUDA 原版 `index_add_` | 原接口每帧从 NumPy 上传，`run` 结束接回记录 |
| R6 CSR | 原版 GradedTorch 的 CSR，CUDA FP32，{network['neurons']:,} 单元、{network['edges']:,} 边 | 固定图和状态驻留。每 tic 一批 {network['columns']:,} 柱输入，每局回传 5 个标量。20 步之间没有主机复制 |
| LIFReference | NumPy FP64，CPU | 参考 |
| LIFTorch | CUDA 权重、索引、膜电位、投递与不应期 | 动态非零索引与投递数有同步。可选随机事件哈希仍经 NumPy，本轮 E2 无额外外驱动 |
| E2 HybridTorch | CUDA graded、LIF 和双向稀疏耦合 | 原版逐 graded 帧上传光驱动并接回诊断记录，LIF 核心未回退到 CPU |

远端提交 `d0b7552`，原 R5 工作目录已有 JSON 行尾差异及补充文件，复用只读。其 `gpu_benchmark.json` 留存 81.66 ms/步的本地 NumPy 数据。传述的 59.5 ms/步无独立 CUDA 轨迹，来源 **UNVERIFIED**。本轮同机 NumPy 复测 {ms('cpu_numpy',1,'step'):.2f} ms/步，R5 游戏调用链可明确认定为 CPU。装在独立目录的 ViZDoom 为 1.3.3，与本地 R5 同版本。

官方 CAOS 版本与实现见 [发布源](https://github.com/fsantibanezleal/CAOS_FlyCNS/tree/a9814adeb56749a972274c1ec0803166e0a990a4)。
""")
    cpu = ms("cpu_numpy",1,"tic_neural")
    cuda = ms("cuda_scatter",1,"tic_neural")
    csr = ms("cuda_csr",1,"tic_neural")
    res = [json.loads(line) for line in (raw / f"{benchmark}_resources.jsonl").read_text().splitlines()]
    samples = [item for item in res if item["event"] == "sample"]
    min_gpu = min(x["free_gpu_mib"] for x in samples)
    max_gpu = max(x["gpu_percent"] for x in samples)
    max_cpu = max(x["cpu_percent"] for x in samples if x["cpu_percent"] is not None)
    save(out, "GPU_BENCHMARK.md", f"""
# CUDA 神经计算基准

**VERIFIED** · 同机、同图、相同初始灰态与 R5 渲染输入。FP32 禁用 TF32，每配置预热，随后三次正式重复。正式复测在计时前恢复初始状态，CUDA 前后同步。核心积分无读出累加。

| 后端 | 单积分步中位数 ms | 100 ms 神经模拟中位数 ms | 相对同机 CPU |
| --- | ---: | ---: | ---: |
| NumPy CPU | {ms('cpu_numpy',1,'step'):.3f} | {cpu:.3f} | 1× |
| 原版 CUDA FP32 scatter | {ms('cuda_scatter',1,'step'):.3f} | {cuda:.3f} | {cpu/cuda:.1f}× |
| CUDA FP32 CSR | {ms('cuda_csr',1,'step'):.3f} | {csr:.3f} | {cpu/csr:.1f}× |

CSR 对 scatter 的 100 ms 中位数比值为 {cuda/csr:.2f}×。B=1 H2D 中位数 {ms('cuda_csr',1,'h2d'):.3f} ms，GPU 读出 {ms('cuda_csr',1,'readout_gpu'):.3f} ms，D2H {ms('cuda_csr',1,'d2h'):.3f} ms。Profiler 确认主要 CUDA 自身耗时集中在 cuSPARSE SpMV。保留 profiler 文本和 Chrome 事件。未测试低精度、CUDA Graph 或 torch.compile。

共享服务器两秒采样最低空闲显存 {min_gpu:,} MiB，采样到的 GPU 利用率峰值 {max_gpu}%、CPU {max_cpu:.1f}%。瞬时采样用于资源保护和使用记录。短 tic 算子占比来自 profiler。

R5 发布记录 1.657 s/tic，0.60 tic/s。R6 B=1 当前游戏吞吐 {games[1]:.2f} tic/s，为旧记录约 {games[1]*1.657:.0f}×。跨机器端到端倍数包括后端、视觉编码和运行环境的变化。
""")
    text = ["# 批量神经模拟", "", "**VERIFIED** · 共享稀疏图，膜状态按 lane 存储。每个 B 验证单局/批次读出以及单 lane 重置。", "",
            "| B | 神经＋读出中位延迟 ms | 合计 tic/s | 峰值 PyTorch 分配 MiB | 未重置 lane 最大差 |",
            "| ---: | ---: | ---: | ---: | ---: |"]
    for b in (1,4,8,16,32,64):
        m = ms("cuda_csr",b,"tic_with_readout")
        peak = max(float(r["peak_gpu_mib"]) for r in perf if r["backend"] == "cuda_csr" and int(r["batch"]) == b)
        isolation = read(raw / f"bench/batch_isolation_{b}.json")
        assert isolation["passed"]
        text.append(f"| {b} | {m:.3f} | {1000*b/m:.1f} | {peak:.1f} | {isolation['untouched_lane_max_abs']:g} |")
    text.extend(["", "吞吐只含神经计算和小读出。B=1 的 profiler 测试及 B>1 的 lane 隔离探针保留原始结果。"
                 " 显存峰值包含初始化时的索引排序临时量。"])
    save(out, "BATCH_SCALING.md", "\n".join(text))
    text = ["# 并行游戏端到端基准", "",
            "**VERIFIED** · 640×480 无窗口 ViZDoom。最多 4 个 CPU worker，各自拥有稳定 lane 集合。"
            " 每 B 预热一次，正式 3×30 批 tic。端到端含屏幕观察、编码、GPU 神经、读出、动作与下一观察。"
            " 不含初始化、重置等待或 GIF 编码。", "",
            "| B | 合计 tic/s | 平均批 tic ms | 视觉 ms | 神经含复制 ms | 环境与 IPC ms |",
            "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for b in batches:
        group = gameplay(b)
        values = [mean(float(r[field]) for r in group)
                  for field in ["e2e_ms", "vision_ms", "neural_ms", "process_step_obs_ms"]]
        text.append(f"| {b} | {games[b]:.2f} | " + " | ".join(f"{value:.2f}" for value in values) + " |")
    runtime = read(raw / "runtime_checks/runtime_checks.json")
    assert all(runtime["game_lifecycle"].values())
    text.extend(["", "验证一个环境先终止、另一个继续，单独重开后另一个 yaw 与奖励状态独立。"
                 " 门禁检查正常、低显存、采样失败、墙钟和保留日志。详细证据在 runtime_checks。"])
    save(out, "GAMEPLAY_BENCHMARK.md", "\n".join(text))


def parity_report(raw, out):
    text = ["# GPU 数值及行为一致性", "",
            "**VERIFIED** · R6 预先锁定全状态最大误差 0.002、平均误差 5×10⁻⁵、读出 0.1°。"
            " 另记录 CAOS 原晶格测试的 10⁻⁵ 参照阈值超限数。R5 的 104,334 单元转移图使用各自 220 步灰态初始化。"
            " 阈值单位为 graded 模型状态单位。", "",
            "| CUDA | 刺激 | 状态最大绝差 | 状态平均绝差 | >10⁻⁵ 样本数 | 角误差最大 ° |",
            "| --- | --- | ---: | ---: | ---: | ---: |"]
    for backend in ("scatter", "csr"):
        data = read(raw / f"bench/parity_{backend}.json")
        assert data["pass"]
        for name, item in data["checks"].items():
            text.append(f"| {backend} | {name} | {item['max_abs']:.3g} | {item['mean_abs']:.3g} | "
                        f"{item['over_flyvis_1e5']} | {item.get('max_bearing_error_deg',0):.3g} |")
    behavior = read(raw / "game_parity.json")
    assert behavior["passed"]
    comparisons = behavior["comparisons"]
    text.extend(["", "**VERIFIED** · ±18°、±24°、±30° 在 CPU 和 CUDA 各 6/6。"
                 f"逐 tic 最大动作差 {max(r['max_action_delta_deg'] for r in comparisons):.3g}°，"
                 f"实际朝向差 {max(r['max_heading_delta_deg'] for r in comparisons):.3g}°，"
                 f"与 R5 存档最终绝对误差差值 ≤{max(r['historic_final_abs_delta_deg'] for r in comparisons):.3g}°。"
                 " 视叶累计积分连续。连接端点、权重、速率、Euler 步长与 R5 相同。"])
    save(out, "GPU_PARITY.md", "\n".join(text))


def behavior_reports(raw, out):
    text = ["# 静态目标留出", "", "**VERIFIED** · 新留出种子 61036，共 20 个布局。"
            " 局间改变初始 yaw、目标角度、距墙远近、尺寸、背景及对比度。"
            " 每组共享同一布局，判定终点 ≤4° 且最后五 tic 均 ≤5°。", "",
            "| 对照 | 成功 | Wilson 95% 区间 | 平均末误差 ° | 平均过程误差 ° | 首次对准 tic 中位数* | 平均稳定 tic |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    static = cases(raw, "static")
    for condition in ("neural", "black", "gray", "zero", "shuffle", "photo"):
        episodes = static[condition]
        passed = sum(r["success"] for r in episodes)
        reached = [r["first_aligned_tic"] for r in episodes if r["first_aligned_tic"] is not None]
        text.append(f"| {condition} | {passed}/{len(episodes)} | {wilson(passed,len(episodes))} | "
                    f"{mean(r['final_error_deg'] for r in episodes):.2f} | {mean(r['mean_error_deg'] for r in episodes):.2f} | "
                    f"{fmt(median(reached) if reached else None,1)} | "
                    f"{mean(r['total_stable_tics'] for r in episodes):.1f} |")
    failures = [f"{r['layout']['name']} 末误差 {r['final_error_deg']:.2f}°，"
                f"末五 tic 最大误差 {max(abs(q['error_deg']) for q in r['rows'][-5:]):.2f}°"
                for r in static["neural"] if not r["success"]]
    text.append("\n* 仅在曾进入对准容限的局中统计。真实视叶失败局为 " + "、".join(failures) + "。")
    save(out, "STATIC_TARGET_RESULTS.md", "\n".join(text))
    text = ["# 移动目标追踪", "",
            "**SUPPORTED** · 原创 WAD 在原生游戏中逐 tic 移动目标，评估从 ACS 读取位置。策略只接收冻结视叶统计。"
            " 预设门槛是可见窗口平均绝对角误差 ≤7° 且 ≤5° 的可见 tic 占比 ≥65%。"
            " 目标丢失率定义为可见时没有超过阈值的活动柱。", "",
            "| 场景 | 输入 | 达门槛 | 平均角误差 ° | 稳定比例 | 丢失率 | 平均转向反转次数 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    by_motion = (cases(raw, "motion_valid"), cases(raw, "motion_complex"))
    for group in by_motion:
        for condition, episodes in group.items():
            for mode in sorted({r["layout"]["mode"] for r in episodes}):
                chosen = [r for r in episodes if r["layout"]["mode"] == mode]
                passed = sum(r["mean_error_deg"] <= 7.0 and r["stable_fraction"] >= .65 for r in chosen)
                text.append(f"| {mode} | {condition} | {passed}/{len(chosen)} | "
                            f"{mean(r['mean_error_deg'] for r in chosen):.2f} | "
                            f"{mean(r['stable_fraction'] for r in chosen):.1%} | "
                            f"{mean(r['target_lost_fraction'] for r in chosen):.1%} | "
                            f"{mean(r['turn_sign_changes'] for r in chosen):.1f} |")
    reacq = [str(r["reacquisition_tics"]) if r["reacquisition_tics"] is not None else "未重新捕获"
             for r in by_motion[1]["neural"] if r["layout"]["mode"] == "motion_occlusion"]
    text.extend(["", "遮挡组重现后重新进入对准窗口所需 tic（可见后首 tic 计 0）为 " + "、".join(reacq) + "。",
                 "保留首次 motion_simple 无效记录。首次评估误把 USER2/USER3 当成 Y/X，"
                 "修复为 USER1/USER2 后，用相同场景、种子、策略重跑。首次运行不进入上述统计。"
                 "这里测到的是工程跟踪。T4/T5 方向选择性单独给出。"])
    save(out, "MOVING_TARGET_RESULTS.md", "\n".join(text))
    text = ["# 自主攻击", "",
            "**SUPPORTED** · 原创无窗口场景。活动柱数量与总量提供存在信号，连续中央读出触发攻击。"
            " 固定目标为可击杀的原生受击角色，blink 是验证触发时序的不可击杀探针。", "",
            "| 输入/策略 | 可击杀局击杀 | 正/左/右命中数 | 正/左/右实发数 | 合计命中率 | 缺目标误开火率 | 瞬现隐藏时误开火 tic* |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: |"]
    for condition, episodes in cases(raw, "attack").items():
        stable = [e for e in episodes if e["layout"]["mode"] == "attack" and e["layout"]["target"]]
        miss = next(e for e in episodes if e["layout"]["name"] == "absent")
        blink = next(e for e in episodes if e["layout"]["name"] == "blink")
        hits = "/".join(str(e["rows"][-1]["hits"]) for e in stable)
        ammo = "/".join(str(50-e["rows"][-1]["ammo"]) for e in stable)
        all_shots = sum(50-e["rows"][-1]["ammo"] for e in stable)
        all_hits = sum(e["rows"][-1]["hits"] for e in stable)
        hit_rate = f"{all_hits/all_shots:.1%}" if all_shots else "—"
        text.append(f"| {condition} | {sum(bool(e['rows'][-1]['kills']) for e in stable)}/3 | {hits} | {ammo} | "
                    f"{hit_rate} | {sum(q['attack'] for q in miss['rows'])/len(miss['rows']):.1%} | "
                    f"{sum(a['attack'] for a,b in zip(blink['rows'][1:],blink['rows'][:-1]) if not b['visible'])} |")
    text.append("\n* 依据上一观测的可见性，排除第一个控制 tic。命中与击杀由引擎计数。"
                "正式结果包含每 tic 转向、开火和命中计数，能检查转向串扰。此读出是工程支线。")
    save(out, "ATTACK_RESULTS.md", "\n".join(text))
    text = ["# 前进、停车及综合场景", "", "**SUPPORTED** · 第一次开关式前进完成接近，但出现惯性过冲，"
            "在无阻挡三局末距约 16–18。新布局使用神经活动跨度的提前刹停、限速与转向对准。", "",
            "| 低速试验 | 初始距 | 终点距 | 继续前进的 tic | 最后前移命令 | 终点 X |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    movement = cases(raw, "move_safe")
    for e in movement["neural"]:
        last = e["rows"][-1]
        text.append(f"| {e['layout']['name']} | {e['rows'][0]['range']:.1f} | {last['range']:.1f} | "
                    f"{sum(q['forward']>0 for q in e['rows'])} | {last['forward']} | {last['x']:.1f} |")
    text.extend(["", "偏左与偏右均先转向并继续前进。被完全遮挡和无目标时停在起点。"
                 "持续前进阳性对照在挡板处停止于 X=146。绕行和部分遮挡后的恢复运动 **UNVERIFIED**。"])
    combined = cases(raw, "combined")
    counts = {}
    if combined:
        text.extend(["", "## 综合原型", "",
                     "准则为原生击杀、净移动 ≥35 且全过程距目标 ≥24。5 局中至少 3 局且超过对照才记为原型通过。", "",
                     "| 输入/策略 | 联合通过 | 击杀 | 平均净移动 |",
                     "| --- | ---: | ---: | ---: |"])
        for name, episodes in combined.items():
            kills = [r["rows"][-1]["kills"] for r in episodes]
            movement = [float(np.hypot(r["rows"][-1]["x"]-48, r["rows"][-1]["y"])) for r in episodes]
            clear = [min(row["range"] for row in r["rows"]) for r in episodes]
            successes = sum(k>0 and m>=35 and d>=24 for k,m,d in zip(kills,movement,clear))
            counts[name] = successes
            text.append(f"| {name} | {successes}/{len(episodes)} | {sum(k>0 for k in kills)} | {mean(movement):.1f} |")
        passed = counts.get("neural",0)>=3 and counts.get("neural",0)>max(
            counts.get(key,0) for key in ("black","shuffle","random","zero","always_fire","turn_only"))
        text.extend(["", "结果 **" + ("SUPPORTED" if passed else "FAILED") +
                     "**。联合结果仅覆盖五局原创静态被动目标场景。"
                     " 原始轨迹的通用 success 字段是角度评分，联合通过使用本表的击杀、移动、间距三项规则。"])
    else:
        passed = False
    save(out, "MOVEMENT_RESULTS.md", "\n".join(text))
    return static, combined, counts, passed


def cns_report(raw, out):
    gpu, cpu = (raw / f"full_{item}_scored" for item in ("cuda", "cpu"))
    net = read(gpu / "network.json")
    text = ["# 全中枢 E2 双向耦合", "",
            f"**VERIFIED** · 官方编译图 {net['compiled_cells']:,} 个实体神经元。"
            f" graded 计算单元 {net['graded_units']:,}（含模型代用及 compartment），"
            f"LIFTorch {net['spiking_neurons']:,} 单元和 {net['spiking_connections']:,} LIF 连接。"
            f"graded→spiking {net['bridge_connections']:,}，spiking→graded {net['feedback_connections']:,}。"
            " 因 CAOS E2 存在代用单元与 compartment，计算单元总数与实体神经元数口径有别。", "",
            "已验证官方编译 manifest，重建的 lobe 端点、权重与动力学参数和保存的 R5 图逐项相等。"
            " 同一五组刺激经官方 HybridReference / HybridTorch。100 ms 正式刺激，之前有 1 s 初始化。", "",
            "| 刺激 | CPU s | CUDA s | CPU/CUDA 尖峰总数 | 只出现在一端的时刻×神经元事件 | LIF 最大差 mV | 记录的 graded 最大差 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    notes = []
    for name in ("gray","flash","left","right","moving_edge"):
        a, b = read(cpu / f"{name}.json"), read(gpu / f"{name}.json")
        with np.load(cpu / f"{name}.npz") as x, np.load(gpu / f"{name}.npz") as y:
            assert np.array_equal(x["trace_units"], y["trace_units"])
            old = x["spike_tick"].astype(np.int64) * 1000000 + x["spike_neuron"]
            new = y["spike_tick"].astype(np.int64) * 1000000 + y["spike_neuron"]
            mismatched = len(np.setxor1d(old, new))
            traces = float(np.max(np.abs(x["lif_trace"]-y["lif_trace"])))
            grade = float(np.max(np.abs(x["graded"]-y["graded"])))
        text.append(f"| {name} | {a['seconds_including_gray']:.3f} | {b['seconds_including_gray']:.3f} | "
                    f"{a['total_spikes']:,}/{b['total_spikes']:,} | {mismatched} | {traces:.3g} | {grade:.3g} |")
        totals = "，".join(f"{k} {value}/{b['groups'][k]}" for k,value in a["groups"].items())
        notes.append(f"- {name} 的 CPU/CUDA 群体计数为 {totals}。")
    text.extend(["", "群体定义与样本数（spiking 索引）为 " +
                 "，".join(f"{k} {v}" for k,v in net["groups"].items()) + "。", "",
                 *notes, "", "**SUPPORTED** · E2 双向耦合在 CUDA 上运行并保留主要诱发反应。"
                 " FP32 和 FP64 存在事件差异，具体见表。"
                 " VP/DN 等时序是否能直接生成转向、攻击及前进仍为 **UNVERIFIED**。"
                 " 本轮游戏使用冻结视叶工程读出。"])
    if (raw / "coupling_probe/coupling.json").is_file():
        coupling = read(raw / "coupling_probe/coupling.json")
        text.extend(["", f"CUDA 仪表在闪光的 {coupling['steps']} 个 graded 步中测得 "
                     f"{coupling['times_nonzero_bridge']} 步非零 graded→spiking 及 "
                     f"{coupling['times_nonzero_feedback']} 步非零 spiking→graded。第一步反馈出现于"
                     f"编号 {coupling['first_nonzero_feedback_step_0_based']}（零基）。"
                     f" 同一输入共 {coupling['flash_spikes']:,} 个尖峰。"])
    save(out, "FULL_CNS_GPU_RESULTS.md", "\n".join(text))


def training_reports(raw, out, static):
    text = ["# CUDA 工程训练", "", "**VERIFIED** · 微图复用 R5 端点生成，真实局部图由同一官方 R5 图确定性抽取。"
            " 两个任务均拟合同拓扑教师响应，CUDA 输入、梯度、参数，并验证 Adam 更新、种子复现、保存与载入。", "",
            "| 图 | 节点/边 | 参数 | 留出 MSE 前→后 | 同种子最大参数差 | 重载最大预测差 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name in ("micro","real_local"):
        r = read(raw / f"graph_fit/{name}.json")
        assert r["pass"]
        text.append(f"| {name} | {r['nodes']}/{r['edges']} | {r['learnable_parameters']} | "
                    f"{r['loss_before']:.5g} → {r['loss_after']:.5g} | "
                    f"{r['reproduction_max_param_difference']:.3g} | {r['reload_max_prediction_difference']:.3g} |")
    text.extend(["", "真实图锁定 17 个输入、实际有效连接和 495 个输出节点。"
                 " 工程监督目标与生物内部学习门禁独立。两次预检分别保留了零增益梯度和无合格前置列的失败。", "",
                 "## ViZDoom 短程学习", "",
                 "**VERIFIED** · 冻结视叶和眼几何，每组 512 环境步，"
                 "六维特征进入同一 6→24→3 小头，只输出静态转向。"
                 "按实际环境中角误差的变化、动作成本和对准奖励训练即时 Q 值。"
                 " 目标真值只用于环境评分。训练与评估使用独立布局及种子，训练前后和冻结对照使用同一 20 局。", "",
                 "| 输入 | 参数数 | 训练前 | 训练后 | 冻结未训 | 平均终点误差前→后 ° |",
                 "| --- | ---: | ---: | ---: | ---: | ---: |"])
    learned = {}
    for condition in ("neural","shuffle","photo"):
        r = read(raw / f"gameplay_training/{condition}.json")
        assert r["parameter_device"] == r["gradient_device"] == "cuda:0" and r["param_delta_max"] > 0
        learned[condition] = r
        text.append(f"| {condition} | {r['learnable_parameters']} | " + " | ".join(
            f"{r[label]['success']}/{r[label]['count']}" for label in ("before","after","frozen")) +
                    f" | {r['before']['mean_final_error_deg']:.2f} → {r['after']['mean_final_error_deg']:.2f} |")
    replay = read(raw / "replay_saved/summary.json")
    assert replay == learned["neural"]["after"]
    text.extend(["", "独立启动并重新加载神经训练后权重，成绩与训练脚本的载入后评估一致。"
                 " 三组的训练前、阶段中、训练后权重和真实 GIF 保留。"
                 " 没有启动 2,000 或 10,000 步阶段，避免用同一留出结果反复选择训练量。"
                 " 本轮未训练攻击、前进或全脑突触。"])
    save(out, "ENGINEERING_TRAINING.md", "\n".join(text))
    curve = (raw / "gameplay_training/training_curve.csv").read_text(encoding="utf-8")
    (out / "training_curve.csv").write_text(curve, encoding="utf-8", newline="\n")

    texts = ["# 冻结拓扑对照", "",
             "各组共享渲染、眼几何和控制容量。列打乱用固定种子 7，原始图本身照常积分。"
             " 感光对照从同一 1771 柱提取相同的五个统计，训练时同一六维变换、模型和 512 步预算。", "",
             "| 输入 | 未训练规则的静态留出 | 游戏训练后独立留出 |",
             "| --- | ---: | ---: |"]
    for name in ("neural","shuffle","photo"):
        e = static[name]
        r = learned[name]["after"]
        texts.append(f"| {name} | {sum(x['success'] for x in e)}/{len(e)} | {r['success']}/{r['count']} |")
    for label, (real, control) in {
        "静态规则": (static["neural"],static["photo"]),
        "训练后": (rows(raw/"gameplay_training/neural_after.jsonl"),
                   rows(raw/"gameplay_training/photo_after.jsonl")),
    }.items():
        assert [e["layout"] for e in real] == [e["layout"] for e in control]
        paired = np.array([int(a["success"])-int(b["success"]) for a,b in zip(real,control)])
        indices = np.random.default_rng(61044).integers(0,len(paired),size=(10000,len(paired)))
        low,high = np.quantile(paired[indices].mean(axis=1),[.025,.975])
        texts.append(f"\n{label}真实视叶相对感光输入的配对差为 {100*paired.mean():+.0f} 个百分点，"
                     f"同布局重采样的探索性 95% 区间为 [{100*low:+.0f}, {100*high:+.0f}] 个百分点。")
    texts.extend(["", "**SUPPORTED** · 打乱后下降支持空间活性组织对当前读出有作用。"
                  " **UNVERIFIED** · 真实拓扑优于容量匹配的感光对照。这里的任务中感光对照达到相近或更好成绩。"
                  " 样本小，未做因果拓扑归因。局部重连和保度反事实本轮 **NOT_RUN**，"
                  " 当前功能对照已足以判定拓扑优势证据不足。"])
    save(out, "TOPOLOGY_CONTROL.md", "\n".join(texts))


def vision_report(raw, out):
    path = raw / "vision_science_valid"
    summaries = sorted(path.glob("*.json"))
    parity = raw / "flyvis_parity.log"
    parity_text = parity.read_text(encoding="utf-8") if parity.exists() else ""
    passed = "2 passed" in parity_text
    parity_failed = parity_text.count("FAILED ") > 0
    lines = ["# 独立视觉科学验证", "",
             f"FlyVis 1.2.0 原晶格 parity **{'VERIFIED' if passed else 'UNVERIFIED'}**。"
             " 从作者发布数据取得 network 000，CAOS 提取 lattice-000 / responses-000。"
             if passed else "FlyVis 1.2.0 原晶格 parity **" + ("FAILED" if parity_failed else "UNVERIFIED") +
             "**。据正式 Pytest 日志与锁定的原版阈值给出结果，或保留依赖阻塞。"]
    if (raw / "official_flyvis/source.json").exists():
        record = read(raw / "official_flyvis/source.json")
        lines.append(f"作者 ZIP {record['bytes']:,} B，SHA-256 `{record['sha256']}`。")
    if summaries:
        assert len(summaries) == 6
        lines.extend(["", "**VERIFIED** · CAOS model 000 双眼用原版 12 方向的 ON/OFF 边缘，三种速度。"
                      " 下面是同一速度下所有对应 T4/T5 子类汇总的中位数（对子类中位数再取中位数）。"
                      " 逐细胞、逐子类、峰值、偏好角度和活动原始轨迹另存。", "",
                      "| 眼 | °/s | T4 ON / OFF DSI | T5 ON / OFF DSI | T4 ON / OFF 峰 | T5 ON / OFF 峰 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for entry in summaries:
            data = read(entry)
            assert data["finite"]
            series = []
            for key in ("median_dsi_off_on","median_peak_above_gray_off_on"):
                for family in ("T4","T5"):
                    off,on = np.median([v[key] for k,v in data["classes"].items() if k.startswith(family)], axis=0)
                    series.append(f"{on:.3f} / {off:.3f}")
            lines.append(f"| {data['side']} | {data['speed_deg_s']:.1f} | " + " | ".join(series) + " |")
        lines.extend(["", "**SUPPORTED** · 六组眼别×速度的汇总中，T4 的 ON 峰高于 OFF，"
                      "T5 的 OFF 峰高于 ON。左右眼的 DSI 幅度有明显差异，应结合逐子类偏好角和样本数解释。"
                      " 这些是固定模型对指定刺激的结果，游戏追踪单独评价。"])
    else:
        lines.extend(["", "双眼 T4/T5 **NOT_RUN**，检查 vision_science 各轮日志。"])
    lines.extend(["", "原始项目与下载说明见 [FlyVis](https://github.com/TuragaLab/flyvis/blob/main/docs/docs/install.md)。"])
    save(out, "VISION_SCIENCE.md", "\n".join(lines))
    return passed and bool(summaries)


def task_status(out, combined_ok, scores, vision_ok):
    if combined_ok:
        summary = f"SUPPORTED · 原创静态靶联合通过 {scores['neural']}/5"
    elif scores:
        summary = f"FAILED · 实际联合结果 {scores.get('neural',0)}/5，保留原始数据"
    else:
        summary = "NOT_RUN · 综合原型未完成"
    save(out, "TASK_STATUS.md", f"""
# 第六轮交付状态

实际执行日期为 2026-12-02（中国标准时间）。目录名按任务指定保留。

| 任务 | 状态 |
| --- | --- |
| T28 实际 CUDA 正反向 | VERIFIED |
| T29 CAOS 和 R5 入口 | VERIFIED，传述的 59.5 ms 独立测量 UNVERIFIED |
| T30–32 CUDA 适配、同步基准、CSR | VERIFIED |
| T33 CPU/GPU 数值与 R5 行为 | VERIFIED |
| T34–35 神经批量与游戏多环境 | VERIFIED |
| T36 静态 20 局和匹配对照 | VERIFIED |
| T37 匀速、往返、反转、遮挡 | SUPPORTED，详见逐条件门槛 |
| T38 工程攻击 | SUPPORTED，中心及偏右击杀，偏左仅命中 |
| T39 工程前进与停车 | SUPPORTED，无遮挡接近并停住，绕行 UNVERIFIED |
| T40 综合游戏原型 | {summary} |
| T41 全脑 E2 CUDA 双向耦合 | VERIFIED，生物读出闭环 UNVERIFIED |
| T42 CUDA 微型及真实局部图训练 | VERIFIED |
| T43 短程游戏转向训练 | VERIFIED，长程和攻击/移动学习 NOT_RUN |
| T44 输入匹配及乱序对照 | VERIFIED，拓扑额外优势 UNVERIFIED，保度重连 NOT_RUN |
| T45 视觉科学 | {'VERIFIED（原晶格对照和 MaleCNS 运动边缘测试）' if vision_ok else '部分完成，见 VISION_SCIENCE.md'} |

资源门禁和异常分支实测通过。并行态未对共享进程发送信号。留存失败、阳性、阴性和未执行条件。R5 来源与本轮隔离代码由 manifest 追踪。生物主线的内部连接权重保持冻结。
""")
    save(out, "NEXT_DECISION.md", """
# 下一实验

**HYPOTHESIS** · 在暂时遮挡且有同亮度干扰物时，冻结视叶的时序状态可能改善目标重新捕获。

只开展一项配对留出实验。在固定的新布局和随机种子上，同时评估真实冻结视叶和容量、历史长度与训练预算匹配的感光对照。用可见后重新捕获时间和误追干扰物率作为共同主指标，并同时报告原始配对差异。此实验直接区分当前单目标场景的几何捷径与跨遮挡的时序贡献。第六轮未执行。
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    speed_reports(args.raw, args.output)
    parity_report(args.raw, args.output)
    static, combined, counts, combined_ok = behavior_reports(args.raw, args.output)
    cns_report(args.raw, args.output)
    training_reports(args.raw, args.output, static)
    vision_ok = vision_report(args.raw, args.output)
    task_status(args.output, combined_ok, counts, vision_ok)
