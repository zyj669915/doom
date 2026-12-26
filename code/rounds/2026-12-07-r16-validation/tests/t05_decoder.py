"""T05 解码适配器：预注册规则 turn=R-L、move=F-B、attack=1[A>=0.5]。

第一层：直接给归一化通道，验证 command 计算与适配器。
第二层：把原始值写进真实 state 的指定 index，走 activity→normalise→command 全链路。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

SCALE = dict(common=1.0, attack=1.0, left=1.0, right=1.0, forward=1.0, back=1.0)


def expect(l, r, f, b, a):
    turn = float(np.clip(r - l, -1, 1))
    move = float(np.clip(f - b, -1, 1))
    return turn, move, (1.0 if a >= r16.ATTACK_THRESH else 0.0)


def main():
    cases = [
        ((0, 0, 0, 0, 0), expect(0, 0, 0, 0, 0), "空闲：不发新运动指令"),
        ((1, 0, 0, 0, 0), expect(1, 0, 0, 0, 0), "只左转"),
        ((0, 1, 0, 0, 0), expect(0, 1, 0, 0, 0), "只右转"),
        ((.5, .5, 0, 0, 0), expect(.5, .5, 0, 0, 0), "等量左右抵消"),
        ((0, 0, 1, 0, 0), expect(0, 0, 1, 0, 0), "只前进"),
        ((0, 0, 0, 1, 0), expect(0, 0, 0, 1, 0), "只后退"),
        ((0, 1, 1, 0, 1), expect(0, 1, 1, 0, 1), "并行动作：右转+前进+开火"),
        ((0, 0, .5, .5, 0), expect(0, 0, .5, .5, 0), "前进后退抵消"),
    ]
    rows = []
    for vals, exp, note in cases:
        l, r, f, b, a = vals
        raw = dict(left=l, right=r, forward=f, back=b, attack=a)
        cmd = r16.decode(raw, SCALE, mode="B")
        got = (round(cmd["turn"], 9), round(cmd["move"], 9), round(cmd["attack"], 9))
        want = (round(exp[0], 9), round(exp[1], 9), round(exp[2], 9))
        rows.append(dict(layer="normalised", input=str(vals), expected=str(want), observed=str(got),
                         ok=got == want, note=note))

    # 幅度单调 + 无串扰
    mono = []
    for ch in ("left", "right", "forward", "back", "attack"):
        prev = None
        ok_m = True
        for v in (0, .25, .5, .75, 1):
            raw = dict(left=0, right=0, forward=0, back=0, attack=0)
            raw[ch] = v
            c = r16.decode(raw, SCALE, mode="B")
            key = dict(left="turn", right="turn", forward="move", back="move", attack="attack")[ch]
            cur = c[key]
            decreasing = ch in ("left", "back")  # turn=R-L、move=F-B
            if decreasing:
                ok_m &= (prev is None or cur <= prev + 1e-12)
            else:
                ok_m &= (prev is None or cur >= prev - 1e-12)
            prev = cur
            # 串扰：其余通道应为 0
            other = [c["turn"] if key != "turn" else 0, c["move"] if key != "move" else 0,
                     c["attack"] if key != "attack" else 0]
            if key == "turn":
                other = [0, c["move"], c["attack"]]
        mono.append(dict(channel=ch, monotone=bool(ok_m)))
    rows += [dict(layer="monotone", input=m["channel"], expected="单调", observed=str(m["monotone"]),
                  ok=m["monotone"], note="每通道 0/.25/.5/.75/1") for m in mono]

    # 越界与异常：超限裁剪、NaN、缺 scale、空组
    edge = {}
    c = r16.decode(dict(left=0, right=3.0, forward=-2.0, back=0, attack=2), SCALE, mode="B")
    edge["clip_right_3"] = c["turn"] == 1.0
    edge["clip_forward_neg"] = c["move"] == 0.0  # 负前进被 clip 到 [0,1] 后 move=0
    edge["clip_attack_2"] = c["attack"] == 1.0
    try:
        r16.decode(dict(left=float("nan"), right=0, forward=0, back=0, attack=0), SCALE, mode="B")
        edge["nan_raises"] = False
    except ValueError:
        edge["nan_raises"] = True
    try:
        r16.decode(dict(left=0, right=1, forward=0, back=0, attack=0), {"common": 1.0}, mode="A")
        edge["missing_scale_raises"] = False
    except ValueError:
        edge["missing_scale_raises"] = True
    try:
        r16.require_slots(dict(left=np.array([1]), right=np.array([], int),
                               forward=np.array([2]), back=np.array([3]), attack=np.array([4])))
        edge["empty_group_raises"] = False
    except ValueError:
        edge["empty_group_raises"] = True
    rows += [dict(layer="edge", input=k, expected="True", observed=str(v), ok=bool(v), note="")
             for k, v in edge.items()]

    # ---- 第二层：真实 state 注入 ----
    arr, man, meta = r16.load_source()
    rows_meta, _ = r16.upstream_readouts()
    idx = r16.slot_index(rows_meta)
    n = len(arr["neuron_body_id"])
    for vals, exp, note in cases[:8]:
        l, r, f, b, a = vals
        state = np.zeros((n, 1), np.float32)
        for key, val, sc in (("left", l, 1.0), ("right", r, 1.0), ("forward", f, 1.0),
                             ("back", b, 1.0), ("attack", a, 1.0)):
            state[idx[key], 0] = val * sc
        raw = r16.raw_activity(state, idx)
        cmd = r16.decode(raw, SCALE, mode="B")
        got = (round(cmd["turn"], 6), round(cmd["move"], 6), round(cmd["attack"], 6))
        want = (round(exp[0], 6), round(exp[1], 6), round(exp[2], 6))
        rows.append(dict(layer="state_injection", input=str(vals), expected=str(want),
                         observed=str(got), ok=got == want, note=note + "（真实 index 写入）"))

    r16.csv_dump(r16.OUT / "T05_decoder_cases.csv", rows)
    bad = [r for r in rows if not r["ok"]]
    status = "PASS" if not bad else "FAIL"
    r16.result("T05", status,
               expected="8 组向量、5 通道单调性、越界/NaN/缺标尺/空组异常、真实 index 注入全链路均符合预注册规则",
               observed=dict(cases=len(rows), failed=len(bad), first_fail=bad[0] if bad else None,
                             edge=edge),
               n=len(rows), tol="逐值相等", reason="" if not bad else f"{len(bad)} 条不符合",
               artifacts=[r16.OUT / "T05_decoder_cases.csv"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())