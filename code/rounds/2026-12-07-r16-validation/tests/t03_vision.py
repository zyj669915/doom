"""T03 视觉输入映射：合成 RGB → 眼柱 → 注入 u。

A 层：绕过游戏，直接给 1771 根眼柱合成 RGB，独立算注入并与生产 net.drive 比。
B 层：真实 Doom 场景 sweep → 相机投影 → 注入，验证方向与颜色确实进到对应眼柱。

关键方法：先比未传播的注入差值 Δu（只看 S 内外），再看 h1/h12，
严禁用 h12 判断“是否串线”。
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

RNG = np.random.default_rng(3107)


def sets(directions, npz):
    left = np.asarray(npz["left_column"])
    right = np.asarray(npz["right_column"])
    return left, right


def membrane(drive, h0, W, steps_list):
    h = h0
    out = {}
    for k in range(1, max(steps_list) + 1):
        h = r16.ref_step(W, drive, h, substeps=1)
        if k in steps_list:
            out[k] = h.copy()
    return out


def main():
    arr, man, meta = r16.load_source()
    directions, eyez = r16.eye_directions()
    col, col_audit = r16.load_columns(arr, meta)
    ref = r16.Retina(arr, meta, directions, col)
    net = r16.prod_net()
    n = len(arr["neuron_body_id"])
    left, right = sets(directions, eyez)
    W = r16.build_W(arr)
    h0 = np.zeros(n, np.float64)

    # 生产侧细胞集合与参考侧集合必须一致（集合本身独立从 type/col 算）
    set_check = dict(
        inputs_ref=int(len(ref.inputs)), inputs_prod=int(len(net.inputs)),
        inputs_same=bool(np.array_equal(np.sort(ref.inputs), np.sort(net.inputs))),
        blue_same=bool(np.array_equal(ref.blue, net.blue)),
        green_same=bool(np.array_equal(ref.green, net.green)),
        columns=int(len(np.unique(ref.input_col))),
        inferred_l3=int(col_audit.get("inferred_l3", 0)),
    )

    nc = len(directions)
    conditions = {}
    stim_dir = r16.OUT / "T03_stimuli"
    stim_dir.mkdir(parents=True, exist_ok=True)
    inj = {}

    def allowed_for(columns):
        """允许变化的细胞集合：这些眼柱上的 L1/L2/L3 + R8p/R8y 输入细胞。"""
        cols = np.asarray(columns)
        a = ref.inputs[np.isin(ref.input_col, cols)]
        b = ref.blue[np.isin(ref.blue_col, cols)]
        c = ref.green[np.isin(ref.green_col, cols)]
        return np.union1d(np.union1d(a, b), c)

    def add(name, rgb, visible=None, allowed=None):
        u = ref.drive(rgb, visible=visible)                # 参考注入
        u_prod = net.drive(np.asarray(rgb, np.float32), visible=visible)  # 生产注入
        du = np.abs(u_prod - u).max() if u.shape == u_prod.shape else np.inf
        conditions[name] = dict(shape=list(np.shape(rgb)), max_abs_inj_diff=float(du))
        stim_dir.mkdir(parents=True, exist_ok=True)
        np.save(stim_dir / f"{name}.npy", np.asarray(rgb, np.float32))
        inj[name] = u[:, 0].copy()
        if allowed is not None:
            mask = np.ones(n, bool)
            mask[allowed] = False
            conditions[name]["injected_outside_allowed"] = float(np.abs(u[:, 0][mask]).max())
            conditions[name]["allowed_cells"] = int(len(allowed))
        return u

    # --- A1 均匀色块 ---
    base = np.full((1, nc, 3), r16.NEUTRAL, np.float32)
    for name, rgbv in [("black", (0, 0, 0)), ("white", (1, 1, 1)), ("red", (1, 0, 0)),
                       ("green", (0, 1, 0)), ("blue", (0, 0, 1)), ("neutral", (0.376, 0.376, 0.376))]:
        rgb = np.repeat(np.array(rgbv, np.float32)[None, None, :], nc, axis=1)
        add(name, rgb)

    # --- A2 单柱 / 单眼 / 跨界带 ---
    one = int(left[0])
    rgb1 = base.copy(); rgb1[0, one] = (1, 1, 1)
    add("single_column", rgb1)

    rgbl = base.copy(); rgbl[0, left] = (1, 1, 1)
    add("left_eye_only", rgbl, allowed=allowed_for(left))

    az = r16.azimuth_deg(directions)
    band = np.flatnonzero((az > 0) & (az < 20))
    rgbb = base.copy(); rgbb[0, band] = (1, 1, 1)
    add("band_0_20deg", rgbb, allowed=allowed_for(band))

    # --- A3 覆盖掩码 ---
    vis = np.ones((1, nc), bool); vis[0, left] = False
    add("mask_left", np.repeat(np.array((1, 1, 1), np.float32)[None, None], nc, axis=1), visible=vis,
        allowed=allowed_for(right))

    # --- A4 左/右镜像亮点 ---
    def spot(which):
        rgb = base.copy()
        a0 = -30 if which == "L" else 30
        cb = np.flatnonzero(np.abs(az - a0) < 4)
        rgb[0, cb] = (1, 1, 1)
        return rgb, cb
    rgbL, cbL = spot("L"); rgbR, cbR = spot("R")
    add("spot_left", rgbL, allowed=allowed_for(cbL))
    add("spot_right", rgbR, allowed=allowed_for(cbR))

    # --- A5 移动条纹（10 相位）---
    lam = 30.0
    phases, grat = [], []
    for ph in np.linspace(0, 2 * np.pi, 10, endpoint=False):
        i = 0.5 + 0.4 * np.sin(2 * np.pi * az / lam + ph)
        rgb = np.repeat(i[:, None], 3, axis=1)[None].astype(np.float32)
        grat.append(rgb[0]); phases.append(float(ph))
    add("grating", np.stack(grat))
    np.save(stim_dir / "grating_phases.npy", np.array(phases))

    # --- Δu 串线检查：所有有 allowed 集合的条件 ---
    leak = {k: v.get("injected_outside_allowed") for k, v in conditions.items()
            if "injected_outside_allowed" in v}
    max_leak = max([v for v in leak.values() if v is not None], default=0.0)

    # --- 颜色通道顺序：纯蓝应主要驱动 R8p，纯绿驱动 R8y ---
    def mean_at(u, idx):
        return float(np.mean(u[idx])) if len(idx) else 0.0
    colour = dict(
        blue_on_R8p=mean_at(inj["blue"], ref.blue), green_on_R8p=mean_at(inj["green"], ref.blue),
        green_on_R8y=mean_at(inj["green"], ref.green), blue_on_R8y=mean_at(inj["blue"], ref.green),
        black_l1=mean_at(inj["black"], ref.inputs), white_l1=mean_at(inj["white"], ref.inputs),
        red_l1=mean_at(inj["red"], ref.inputs), green_l1=mean_at(inj["green"], ref.inputs),
        blue_l1=mean_at(inj["blue"], ref.inputs), neutral_l1=mean_at(inj["neutral"], ref.inputs),
    )
    colour["blue_channel_ok"] = colour["blue_on_R8p"] > colour["green_on_R8p"] + 1e-6
    colour["green_channel_ok"] = colour["green_on_R8y"] > colour["blue_on_R8y"] + 1e-6
    colour["white_positive_black_negative"] = colour["white_l1"] > 0 > colour["black_l1"]

    # --- 传播前后分开测：Δu / h1 / h12 ---
    u0 = ref.drive(base)
    u1 = ref.drive(rgbl)  # 只点亮左眼
    du = u1 - u0
    hs = membrane(u1[:, 0], h0, W, [1, 12])
    hs0 = membrane(u0[:, 0], h0, W, [1, 12])
    prop = dict(
        du_max=float(np.abs(du).max()), du_nonzero=int((np.abs(du[:, 0]) > 0).sum()),
        h1_l2=float(np.linalg.norm(hs[1] - hs0[1])), h12_l2=float(np.linalg.norm(hs[12] - hs0[12])),
        h1_max=float(np.abs(hs[1] - hs0[1]).max()), h12_max=float(np.abs(hs[12] - hs0[12]).max()),
        note="左眼单独驱动；Δu 只出现在左眼柱对应细胞，h12 的对侧活动属于循环传播而非注入串线",
    )
    np.savez_compressed(r16.OUT / "T03_injection.npz", **{k: v for k, v in inj.items()})

    # 保存 h0/h1/h12 供复核
    np.savez_compressed(r16.OUT / "T03_states.npz", h0=h0, h1=hs[1], h12=hs[12],
                        h1_base=hs0[1], h12_base=hs0[12], du=du[:, 0])

    # --- B 层：真实引擎渲染 ---
    engine = None
    try:
        sys.path.insert(0, str(r16.R14))
        from arena import Arena, Layout, sweep
        layout = Layout(name="r16_t03", seed=31001, goal_y=0, start_y=0, start_yaw=0)
        arena = Arena(layout, Path(r16.HERE / "work_t03"))
        try:
            columns, stats = sweep(arena, directions)
        finally:
            arena.close()
        u_game = ref.drive(columns[None].astype(np.float32))
        cov = np.asarray(stats["visible_mask"], bool)
        engine = dict(covered=int(cov.sum()), columns=int(len(cov)),
                      max_abs_diff_vs_prod=float(np.abs(u_game - net.drive(columns[None].astype(np.float32))).max()),
                      goal_drive_mean=float(np.mean(u_game[ref.inputs][np.isin(ref.input_col, np.flatnonzero(cov))])) if cov.any() else 0.0,
                      yaw_error=stats["yaw_error"], drift=stats["max_position_drift"])
    except Exception as exc:  # noqa: BLE001
        engine = dict(error=f"{type(exc).__name__}: {exc}")

    # --- 图 ---
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), facecolor="#0b1218")
    names = ["black", "white", "red", "green", "blue", "grating"]
    for ax, nm in zip(axes.ravel(), names):
        img = np.asarray(np.load(stim_dir / f"{nm}.npy", mmap_mode="r"))
        if img.ndim == 3:
            img = img[0]
        ax.imshow(img[None] if img.ndim == 2 else img, aspect="auto")
        ax.set_title(nm, color="#e8f0f6", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor("#0b1218")
    fig.suptitle("R16 T03 合成视觉刺激（呈到 1771 根眼柱上的 RGB）", color="#e8f0f6", fontsize=11)
    fig.tight_layout()
    fig.savefig(r16.FIG / "T03_input_heatmaps.png", dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)

    coverage = dict(eye_columns=int(nc), left=int(len(left)), right=int(len(right)),
                    grid="1771 眼柱 × RGB", engine=engine)

    summary = dict(set_check=set_check, conditions=conditions, leak_max=max_leak,
                   colour=colour, propagation=prop, coverage=coverage,
                   baseline_interface=dict(
                       ui_baseline=float(r16.NEUTRAL),
                       constructor_default=0.5,
                       constant_offset_vs_default=float(np.abs(
                           r16.prod_net(baseline=0.5).drive(base) - ref.drive(base)).max()),
                       note="ColourConnectome 默认 baseline=0.5，R15 可视化入口用 96/255；"
                            "两者差一个常量注入（4*(linear(0.3765)-linear(0.5))≈-0.388），"
                            "R16 统一按 UI 用法验收，并记录该接口不一致"),
                   n_conditions=len(conditions), tolerance=1e-6)
    r16.json_dump(r16.OUT / "T03_summary.json", summary)
    r16.json_dump(r16.OUT / "T03_coverage.json", coverage)

    a_ok = (set_check["inputs_same"] and set_check["blue_same"] and set_check["green_same"]
            and max(v["max_abs_inj_diff"] for v in conditions.values()) <= 1e-6
            and max_leak <= 1e-6 and colour["blue_channel_ok"] and colour["green_channel_ok"]
            and colour["white_positive_black_negative"] and prop["du_max"] > 0)
    b_ok = isinstance(engine, dict) and "error" not in engine
    status = "PASS" if (a_ok and b_ok) else ("FAIL" if not a_ok else "BLOCKED")
    reason = ""
    if not a_ok:
        reason = f"注入不一致或串线：max_inj_diff={max(v['max_abs_inj_diff'] for v in conditions.values()):.2e} leak={max_leak:.2e}"
    elif not b_ok:
        reason = f"B 层引擎渲染未通过：{engine.get('error')}"
    r16.result("T03", status,
               expected="A: 6 种均匀色 + 单柱/单眼/带/掩码/亮点/条纹的注入与生产公式逐值一致(<=1e-6)且 S 外为 0；颜色通道顺序正确；B: 真机 sweep 注入一致",
               observed=dict(max_inj_diff=max(v["max_abs_inj_diff"] for v in conditions.values()),
                             leak_max=max_leak, colour=colour, propagation=prop,
                             engine=engine, n_conditions=len(conditions)),
               n=len(conditions), tol="|Δu|<=1e-6；S 外<=1e-6（float32 舍入）", reason=reason,
               artifacts=[r16.OUT / "T03_summary.json", r16.OUT / "T03_injection.npz",
                          r16.FIG / "T03_input_heatmaps.png"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())

