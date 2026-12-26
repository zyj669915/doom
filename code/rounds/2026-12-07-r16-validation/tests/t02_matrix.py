"""T02 独立重构稀疏矩阵 W，与生产 net.W 全量比较。

参考矩阵用 float64 从 compiled/*.bin 独立构建（不调用生产构建函数），
比较方向、结构（缺边/多边）、数值与最大误差，并做三种负对照。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402


def main():
    arr, man, meta = r16.load_source()
    n = len(arr["neuron_body_id"])
    net = r16.prod_net()
    Wp = net.W.tocsr().astype(np.float64)
    Wr = r16.build_W(arr)

    # --- 结构 ---
    struc_ref = (Wr != 0)
    struc_prod = (Wp != 0)
    missing = (struc_ref > struc_prod).nnz
    extra = (struc_prod > struc_ref).nnz

    d = Wr - Wp
    max_abs = float(abs(d).max())
    scale = float(abs(Wr).max())
    max_rel = max_abs / scale if scale else float("inf")
    rms = float(np.sqrt((d.multiply(d)).sum() / max(Wr.nnz, 1)))
    row_ref = np.asarray(abs(Wr).sum(1)).ravel()
    row_prod = np.asarray(abs(Wp).sum(1)).ravel()

    # --- 方向反证：转置后误差应显著更大 ---
    dt = (Wr.T.tocsr() - Wp)
    max_abs_T = float(abs(dt).max())

    # --- 负对照 ---
    rng = np.random.default_rng(2202)
    a, b = 100, 200
    P = csr_matrix((np.ones(n), (np.arange(n), np.arange(n))), shape=(n, n))
    perm = np.arange(n)
    perm[[a, b]] = perm[[b, a]]
    Pm = csr_matrix((np.ones(n), (perm, np.arange(n))), shape=(n, n))
    W_swap = (Pm @ Wr @ Pm.T).tocsr()
    swap_err = float(abs(W_swap - Wp).max())

    W_sign = Wr.copy()
    k = max(1, W_sign.nnz // 1000)
    idx = rng.choice(W_sign.nnz, size=k, replace=False)
    W_sign.data[idx] *= -1
    sign_err = float(abs(W_sign - Wp).max())

    controls = dict(
        transpose_max_abs=max_abs_T, transpose_ratio=float(max_abs_T / max(max_abs, 1e-30)),
        swap_ids_max_abs=swap_err, swap_ratio=float(swap_err / max(max_abs, 1e-30)),
        flip_edges_max_abs=sign_err, flip_ratio=float(sign_err / max(max_abs, 1e-30)),
        note="负对照必须让误差显著高于基线（ratio>>1）",
    )
    detected = (controls["transpose_ratio"] > 100 and controls["swap_ratio"] > 100
                and controls["flip_ratio"] > 100)

    # --- 误差最大的边样本 ---
    dd = np.abs(d).tocoo()
    order = np.argsort(dd.data)[::-1][:60]
    rows = []
    for j in order:
        i, k2 = dd.row[j], dd.col[j]
        rows.append(dict(post_index=int(i), pre_index=int(k2),
                         post_body_id=int(arr["neuron_body_id"][i]),
                         pre_body_id=int(arr["neuron_body_id"][k2]),
                         ref=float(Wr[i, k2]), prod=float(Wp[i, k2]), abs_diff=float(dd.data[j])))
    r16.csv_dump(r16.OUT / "T02_edge_diff.csv", rows)

    summary = dict(
        neurons=n, edges_source=int(len(arr["csr_count"])),
        edges_kept=int((arr["csr_count"] >= r16.MIN_CONTACTS).sum()),
        nnz_ref=int(Wr.nnz), nnz_prod=int(Wp.nnz),
        structural_missing=int(missing), structural_extra=int(extra),
        max_abs=max_abs, max_rel=max_rel, rms=rms, max_weight=scale,
        row_sum_ref_median=float(np.median(row_ref)), row_sum_prod_median=float(np.median(row_prod)),
        row_sum_gain=float(r16.GAIN), orientation="W[post, pre]，即 W @ h 沿 pre→post 传播",
        dtype_prod=str(net.W.dtype), controls=controls, negative_controls_detected=bool(detected),
        rtol=1e-5, atol=1e-8,
        official_raw_edges="BLOCKED：官方 syn-points(13.1 GB)/edges 原始表不在本地，仅能与编译图核对",
        compiled_manifest_sha256=r16.sha256_file(r16.ROOT / "compiled" / "manifest.json"),
    )
    r16.json_dump(r16.OUT / "T02_matrix_summary.json", summary)
    r16.json_dump(r16.OUT / "T02_negative_controls.json", controls)

    # 容差：float32 存储 + 6.2M 条边的累加，取 max_rel <= 1e-5 作为预注册阈值
    ok = (missing == 0 and extra == 0 and max_rel <= 1e-5 and detected)
    status = "PASS" if ok else "FAIL"
    reason = ""
    if not ok:
        reason = f"缺边={missing} 多边={extra} max_rel={max_rel:.3e} 负对照检出={detected}"
    r16.result("T02", status,
               expected="结构完全一致；max_rel<=1e-5；转置/换ID/翻符号三种负对照都必须被检出",
               observed=dict(max_abs=max_abs, max_rel=max_rel, rms=rms, missing=missing, extra=extra,
                             transpose_ratio=controls["transpose_ratio"], nnz_ref=Wr.nnz, nnz_prod=Wp.nnz),
               n=int(Wr.nnz), tol="max_rel<=1e-5", reason=reason,
               artifacts=[r16.OUT / "T02_edge_diff.csv", r16.OUT / "T02_matrix_summary.json",
                          r16.OUT / "T02_negative_controls.json"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())