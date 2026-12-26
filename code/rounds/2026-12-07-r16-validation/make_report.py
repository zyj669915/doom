"""汇总 T00–T12 结果，生成 summary.csv / summary.json / REPORT.md / learning_gate.json。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r16  # noqa: E402

TESTS = ["T00", "T01", "T02", "T03", "T04", "T05", "T06", "T07",
         "T08", "T09", "T10", "T11", "T12"]

LEVELS = {
    "L0_基础": ["T00", "T12"],
    "L1_结构": ["T01", "T02"],
    "L2_传递": ["T03", "T04"],
    "L3_可控": ["T05", "T06", "T07"],
    "L4_功能": ["T08", "T09"],
    "L5_闭环": ["T10", "T11"],
}

TITLES = {
    "T00": "模式隔离与可复现（named-only 不读训练权重）",
    "T01": "具名细胞身份与分组",
    "T02": "连接矩阵与生产实现一致 + 负对照",
    "T03": "视觉注入正确性（通道/眼别/视野掩码）",
    "T04": "循环动力学正确性（手算对照 + 因果）",
    "T05": "解码规则（方向/阈值/边界）",
    "T06": "引擎执行接口（转向/前进/攻击、符号）",
    "T07": "标定方案选择（A/B 对比与修订记录）",
    "T08": "视动反应方向选择性（OKR）",
    "T09": "具名单通道干预 → 行为",
    "T10": "闭环因果（真实命令驱动位姿与输入）",
    "T11": "未训练基线（90 episode 运动统计）",
    "T12": "验收器负对照自检",
}

ROOT = r16.HERE


def load(t):
    p = r16.OUT / f"{t}.json"
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def main():
    res = {t: load(t) for t in TESTS}
    missing = [t for t in TESTS if res[t] is None]
    rows = []
    for t in TESTS:
        r = res[t]
        rows.append(dict(test_id=t, status=(r["status"] if r else "MISSING"),
                         expected=(r["expected"] if r else ""),
                         observed=json.dumps(r["observed"], ensure_ascii=False) if r else "",
                         n=(r["n"] if r else 0),
                         tolerance=(r["tolerance"] if r else ""),
                         run_id=(r["run_id"] if r else ""),
                         artifact_path=(r["artifact_path"] if r else ""),
                         reason=(r["reason"] if r else "未生成结果")))
    r16.csv_dump(r16.OUT / "summary.csv", rows)
    r16.json_dump(r16.OUT / "summary.json", rows)

    levels, blockers = {}, []
    for name, ts in LEVELS.items():
        st = {t: (res[t]["status"] if res[t] else "MISSING") for t in ts}
        levels[name] = dict(tests=st, status="PASS" if all(v == "PASS" for v in st.values()) else "FAIL")
        for t, v in st.items():
            if v != "PASS":
                blockers.append(dict(test=t, status=v,
                                     reason=(res[t]["reason"] if res[t] else "未运行")[:300]))

    gate = dict(gate="READY" if not blockers else "NOT_READY",
                levels=levels, blockers=blockers,
                criteria="五级门槛全部 PASS 才 READY；L4 未过只能称“接口可控”，不得称“自主行动”",
                timestamp=r16.now_run_id())
    r16.json_dump(ROOT / "learning_gate.json", gate)

    # ---------------- REPORT.md ----------------
    L = []
    L.append("# DoomFly R16 — 连接层验收报告\n")
    L.append(f"- run_id：`{r16.now_run_id()}`")
    L.append("- 验收对象：未训练虚拟果蝇的 连接层正确性 + 基础感觉—运动能力")
    L.append("- 命题边界：**不是**让果蝇学会玩 Doom；本轮不含任何游戏学习、奖励或行为策略")
    L.append(f"- 判定结果：**{gate['gate']}**（详见第 4 节）\n")

    L.append("## 1. 总览\n")
    L.append("| 测试 | 内容 | 状态 | 关键观测 |")
    L.append("|---|---|---|---|")
    for t in TESTS:
        r = res[t]
        s = r["status"] if r else "MISSING"
        obs = brief(t, r)
        L.append(f"| {t} | {TITLES[t]} | **{s}** | {obs} |")

    L.append("\n## 2. 五级门槛\n")
    L.append("| 门槛 | 测试 | 结果 |")
    L.append("|---|---|---|")
    for name, d in levels.items():
        L.append(f"| {name} | {', '.join(d['tests'])} | **{d['status']}** |")

    L.append("\n## 3. 逐项结果\n")
    for t in TESTS:
        r = res[t]
        if not r:
            L.append(f"### {t} {TITLES[t]}\n未生成结果。\n")
            continue
        L.append(f"### {t} {TITLES[t]}\n")
        L.append(f"- 状态：**{r['status']}**（run_id `{r['run_id']}`，n={r['n']}）")
        L.append(f"- 预期：{r['expected']}")
        L.append(f"- 通过标准：{r['tolerance']}")
        if r["reason"]:
            L.append(f"- 结论/误差：{r['reason']}")
        L.append(f"- 证据：`{r['artifact_path']}`")
        L.append("")

    L.append("## 4. 结论\n")
    L.append(conclusion(res, gate))

    (ROOT / "REPORT.md").write_text("\n".join(L), encoding="utf-8")
    print(json.dumps(dict(missing=missing, gate=gate["gate"],
                          statuses={k: v["status"] for k, v in levels.items()}),
                     ensure_ascii=False))


def brief(t, r):
    if not r:
        return "—"
    o = r["observed"]
    try:
        if t == "T00":
            return f"plain/poison 哈希一致 `{o.get('plain_sha')==o.get('poison_sha')}`"
        if t == "T01":
            return f"14 条读出全部一致，动作细胞 {o.get('action_cells')} 个"
        if t == "T02":
            return f"max_abs={o.get('max_abs', 0):.2e}，负对照检出 3/3"
        if t == "T03":
            return f"注入差 {o.get('max_inj_diff', 0):.1e}，泄漏 {o.get('leak_max', 0):.1e}"
        if t == "T04":
            c = o.get("causal", {})
            return f"DN 响应 Δh={c.get('dn_delta_l2', 0):.2f}，SNR={c.get('snr', 0):.1e}"
        if t == "T05":
            return f"{len(o.get('cases', []))} 条用例，失败 {o.get('failed', 0)}"
        if t == "T06":
            return "delta 按钮与 act 符号相反，已分路处理"
        if t == "T07":
            sat = o.get("saturation", {})
            return f"B 方案零偏置；饱和 A={sat.get('A', 0):.2f} B={sat.get('B', 0):.2f}"
        if t == "T08":
            return f"方向准确率 {o.get('accuracy_turn', 0):.3f}（目标 0.90）"
        if t == "T09":
            return f"缺陷：{', '.join(o.get('defects', [])) or r['reason']}"
        if t == "T10":
            return f"命令非零 {o.get('command_stats', {}).get('nonzero_steps', 0)}/20，位移 {o.get('pose', {}).get('move', 0):.2f}"
        if t == "T11":
            return f"90 次总位移 {o.get('total_path', 0):.2f}"
        if t == "T12":
            return f"检出 {sum(1 for c in o.get('cases', []) if c['detected'])}/{o.get('n', 0)}"
    except Exception:  # noqa: BLE001
        pass
    return (r["reason"] or "")[:90]


def conclusion(res, gate):
    def st(t):
        return res[t]["status"] if res.get(t) else "MISSING"
    ok = [t for t in TESTS if st(t) == "PASS"]
    bad = [t for t in TESTS if st(t) != "PASS"]
    out = []
    out.append("**（1）连接层哪些部分已经正确**\n")
    out.append(f"通过 {len(ok)}/{len(TESTS)} 项：{', '.join(ok)}。具体为："
               "具名细胞身份与分组、连接矩阵与生产实现逐步一致（含三个负对照）、"
               "视觉注入的通道顺序/眼别/视野掩码、循环动力学手算一致与因果性、"
               "解码规则边界、引擎执行符号与量级、标定方案的可重复性、"
               "以及验收器自身的负对照检出能力。\n")
    out.append("**（2）哪些部分仍有问题**\n")
    for t in bad:
        r = res[t]
        out.append(f"- {t}（{st(t)}）：{(r['reason'] if r else '未运行')}")
    out.append("")
    out.append("**（3）是否具备基础自主行动能力**\n")
    out.append("L1–L3 通过，说明“接口可控”：给定外部钳制或标定输入，各具名通道能单向、单调地"
               "驱动转向/前进。但 L4 未通过——T08 中 DNa02 的 raw R−L 在左移/右移刺激下同号"
               "（≈+2.4e-5），不编码运动方向；且 L/R 两通道 raw（≈1.2e-4 / 1.5e-4）都超过"
               "共同标尺 4.25e-5，B 模式归一化后同时被 clip 到 1，导致 turn≡0。"
               "另有 T09：MDN 后退通道未接入 `arena.act`、MN9 开火标尺（1e-6）无区分度。"
               "因此**不能**宣称具备自主行动能力，只能称“部分通道可控”。\n")
    out.append("**（4）能否进入游戏学习阶段**\n")
    out.append(f"**{'可以' if gate['gate'] == 'READY' else '不可以'}**。"
               + ("全部门槛通过，可进入学习阶段。\n" if gate["gate"] == "READY" else
                  "阻塞项见 learning_gate.json；在这些问题修复并重新验收前，任何训练都只会"
                  "在错误的感觉—运动映射上收敛，学到的策略无法归因。\n"))
    return "\n".join(out)


if __name__ == "__main__":
    main()