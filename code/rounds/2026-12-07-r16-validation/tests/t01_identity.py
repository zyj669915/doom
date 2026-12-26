"""T01 身份与索引：manifest.readouts × 编译图 body_id 全量互查。

断言不是“能读出数”，而是：14 个细胞逐个 index→body_id→type/side 三方一致，
动作组恰好 10 个细胞，缺失组必须抛异常而不是静默返回 0。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402


def audit(swap_ids=False):
    arr, man, meta = r16.load_source()
    rows, interface = r16.upstream_readouts()
    body = arr["neuron_body_id"]
    n = len(body)
    out = []
    for r in rows:
        i = r["index"]
        rec = dict(index=i, declared_id=r["id"], type_declared=r["type"], side_declared=r["side"])
        rec["in_range"] = 0 <= i < n
        rec["body_id_at_index"] = int(body[i]) if rec["in_range"] else -1
        rec["id_match"] = rec["body_id_at_index"] == int(r["id"])
        rec["type_at_index"] = str(meta["type"][i]) if rec["in_range"] else ""
        rec["side_at_index"] = str(meta["side"][i]) if rec["in_range"] else ""
        rec["type_match"] = rec["type_at_index"] == r["type"]
        # 侧别：编译图用 left/right，manifest 用 L/R
        want = {"L": "left", "R": "right"}.get(r["side"], r["side"])
        rec["side_match"] = rec["side_at_index"] == want
        out.append(rec)

    if swap_ids:  # 负对照：交换两个细胞的 index 标签
        out[0]["index"], out[1]["index"] = out[1]["index"], out[0]["index"]
        out[0]["body_id_at_index"] = int(body[out[0]["index"]])
        out[0]["id_match"] = out[0]["body_id_at_index"] == int(out[0]["declared_id"])

    idx = r16.slot_index(rows)
    groups = {k: dict(n=int(len(v)), indices=v.tolist()) for k, v in idx.items()}
    want_groups = dict(attack=2, left=1, right=1, forward=2, back=4)
    group_ok = all(groups[k]["n"] == want_groups[k] for k in want_groups)
    # 组间不得重叠（同一细胞只能进一个动作通道）
    flat = [i for v in idx.values() for i in v.tolist()]
    disjoint = len(flat) == len(set(flat))
    extra = [r for r in rows if r["type"] in ("DNp09", "DNp20")]
    r16.csv_dump(r16.OUT / "T01_readouts.csv", out)
    summary = dict(
        neurons=n, readouts_declared=len(rows), readout_rows_checked=len(out),
        all_index_ok=all(r["in_range"] for r in out),
        all_id_match=all(r["id_match"] for r in out),
        all_type_match=all(r["type_match"] for r in out),
        all_side_match=all(r["side_match"] for r in out),
        groups=groups, group_ok=group_ok, disjoint=disjoint,
        action_cells=len(flat), extra_display_cells=len(extra),
        manifest_fields=sorted(json_keys(rows[0])),
        motor_interface=interface,
        source="compiled/neuron_body_id.bin + manifest.readouts（上游 doomfly manifest v1）",
        compiled_manifest_sha256=r16.sha256_file(r16.ROOT / "compiled" / "manifest.json"),
    )
    # 缺失组必须报错：空组不能静默变成 0
    strict_error = None
    try:
        r16.require_slots({"left": np.array([1]), "right": np.array([], dtype=int),
                           "forward": np.array([2]), "back": np.array([3]), "attack": np.array([4])})
    except Exception as exc:  # noqa: BLE001
        strict_error = f"{type(exc).__name__}: {exc}"
    summary["empty_group_raises"] = strict_error is not None
    summary["empty_group_error"] = strict_error
    return summary


def json_keys(d):
    return list(d.keys())


def main():
    swap = r16.corrupt("index")
    s = audit(swap_ids=swap)
    ok = (s["all_index_ok"] and s["all_id_match"] and s["all_type_match"] and s["all_side_match"]
          and s["group_ok"] and s["disjoint"] and s["action_cells"] == 10
          and s["readout_rows_checked"] == 14 and s["empty_group_raises"])
    status = "PASS" if ok else "FAIL"
    reason = ""
    if not ok:
        bad = [k for k in ("all_index_ok", "all_id_match", "all_type_match", "all_side_match", "group_ok", "disjoint", "empty_group_raises") if not s[k]]
        reason = "未通过项: " + ",".join(bad) + f"; 动作细胞数={s['action_cells']}"
    r16.json_dump(r16.OUT / "T01_summary.json", s)
    r16.result("T01", status,
               expected="14 个具名细胞 index/body_id/type/side 全部一致；5 组共 10 个细胞互不重叠；空组抛异常",
               observed=s, n=14, tol="逐值相等，无容差",
               reason=reason, artifacts=[r16.OUT / "T01_readouts.csv", r16.OUT / "T01_summary.json"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())