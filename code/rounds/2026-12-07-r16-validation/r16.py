"""R16 连接层验收 —— 独立参考实现与公共工具。

本模块刻意不 import 生产侧 controller.py / colour_controller.py：
所有参考量（矩阵、注入、单步更新、指令适配）都在这里按公式重新实现，
以便与生产实现做逐值比较，而不是拿生产实现给自己出题。

生产侧只通过 `prod_net()` 取用，且调用前会记录来源（R16_SRC 环境变量）。
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

ROOT = Path(r"D:\fly\connectome_raw\remote_r5\diagnostics\2026-12-01-full-vision-r5")
UPSTREAM = Path(r"D:\fly\doomfly\outputs\doom\malecns_v1")
R13 = Path(r"D:\doom\code\rounds\2026-12-06-connectome-rnn-r13")
R14 = Path(r"D:\doom\code\rounds\2026-12-06-doom-vision-r14")

HERE = Path(__file__).resolve().parent
OUT = Path(os.environ.get("R16_OUT", str(HERE / "out")))
FIG = Path(os.environ.get("R16_FIG", str(HERE / "figures")))
LOGS = HERE / "logs"
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)
LOGS.mkdir(parents=True, exist_ok=True)

MIN_CONTACTS = 5
GAIN = 0.9          # ColourConnectome 里写死的 gain（不是 controller.py 默认的 2.5）
ALPHA = np.float32(0.75)
SUBSTEPS = 5        # 一次 step_rgb = 5 个神经子步（生产实现固定值）
NEUTRAL = 96 / 255
ATTACK_THRESH = 0.5

# 负对照注入开关：由环境变量控制，只在 T12 的测试副本里使用，生产代码不读它。
CORRUPT = os.environ.get("R16_CORRUPT", "").strip()


def corrupt(name: str) -> bool:
    return CORRUPT == name


def now_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%S")


# --------------------------------------------------------------------------- io
def json_dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=_np_default)
    path.write_text(text, encoding="utf-8")
    return path


def _np_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def csv_dump(path, rows, fields=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fields = fields or list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    return path


def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def result(test_id, status, expected, observed, n=0, tol="", reason="", artifacts=None, run_id=""):
    """统一结论行，同时写 out/<id>.json 并打印，供 run_all 汇总。"""
    rec = dict(test_id=test_id, status=status, expected=expected, observed=observed,
               n=int(n), tolerance=tol, run_id=run_id or time.strftime("%Y%m%dT%H%M%S"),
               reason=reason, artifact_path=";".join(str(a) for a in (artifacts or [])))
    json_dump(OUT / f"{test_id}.json", rec)
    print(json.dumps(rec, ensure_ascii=False), flush=True)
    return rec


def exit_code(status):
    return {"PASS": 0, "FAIL": 1, "BLOCKED": 2}.get(status, 3)


# ------------------------------------------------------------------- 数据源
def load_source(root=ROOT):
    """直接按 manifest 读原始 bin，不用生产 read_graph()。"""
    root = Path(root)
    man = json.loads((root / "compiled" / "manifest.json").read_text(encoding="utf-8"))
    arr = {}
    for e in man["arrays"]:
        p = root / "compiled" / e["file"]
        if p.stat().st_size != e["bytes"]:
            raise ValueError(f"compiled 文件大小不符: {p}")
        arr[e["name"]] = np.fromfile(p, dtype=e["dtype"]).reshape(tuple(e["shape"]))
    s = man["strings"]
    meta = dict(type=np.array(s["type"])[arr["neuron_type"]],
                superclass=np.array(s["superclass"])[arr["neuron_superclass"]],
                side=np.array(s["side"])[arr["neuron_side"]],
                partition=np.array(s["partition"])[arr["neuron_partition"]])
    return arr, man, meta


def build_W(arr, gain=GAIN, min_contacts=MIN_CONTACTS):
    """参考矩阵：W[post, pre] = log1p(contacts) * sign(pre)，再按行 L1 归一到 gain。

    与生产代码同公式，但用 float64 独立重写（含重复边求和、零权剔除）。
    """
    n = len(arr["neuron_body_id"])
    ptr, idx, cnt = arr["csr_indptr"], arr["csr_indices"], arr["csr_count"]
    sign = arr["neuron_sign"]
    pre = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr))
    keep = cnt >= min_contacts
    pre, post = pre[keep], idx[keep].astype(np.int64)
    w = np.log1p(cnt[keep].astype(np.float64)) * sign[pre].astype(np.float64)
    m = w != 0
    W = coo_matrix((w[m], (post[m], pre[m])), shape=(n, n)).tocsr()
    W.sum_duplicates()
    if corrupt("sign"):
        W.data[: max(1, W.nnz // 1000)] *= -1
    scale = np.asarray(abs(W).sum(axis=1)).ravel()
    W.data *= np.repeat(gain / np.maximum(scale, 1.0), np.diff(W.indptr))
    if corrupt("transpose"):
        W = W.T.tocsr()
    return W


# ---------------------------------------------------------------- 视觉注入
def linear_rgb(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("RGB 必须为 [0,1] 有限值")
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


class Retina:
    """参考注入器：只依赖原始元数据 + 列号数组，公式按文档重写。"""

    def __init__(self, arr, meta, directions, col, baseline=NEUTRAL):
        self.n = len(arr["neuron_body_id"])
        self.directions = np.asarray(directions, np.float64)
        self.col = np.asarray(col)
        typ = meta["type"]
        self.inputs = np.flatnonzero(np.isin(typ, ["L1", "L2", "L3"]) & (self.col >= 0))
        self.input_col = self.col[self.inputs]
        self.blue = np.flatnonzero((typ == "R8p") & (self.col >= 0))
        self.blue_col = self.col[self.blue]
        self.green = np.flatnonzero((typ == "R8y") & (self.col >= 0))
        self.green_col = self.col[self.green]
        self.baseline = np.float32(linear_rgb(baseline))

    def drive(self, rgb, visible=None):
        rgb = np.asarray(rgb, dtype=np.float32)
        if rgb.ndim == 2:
            rgb = rgb[None]
        if rgb.shape[1:] != (len(self.directions), 3):
            raise ValueError("期望 [batch, eye column, RGB]")
        nb = rgb.shape[0]
        vis = np.ones((nb, len(self.directions)), bool) if visible is None else np.asarray(visible, bool)
        if vis.ndim == 1:
            vis = vis[None]
        if corrupt("lr"):
            vis = vis[:, ::-1]
            rgb = rgb[:, ::-1]
        v = linear_rgb(rgb)
        lum = 0.65 * v[:, :, 1] + 0.35 * v[:, :, 2]
        d = np.zeros((self.n, nb), np.float32)
        d[self.inputs] = np.where(vis[:, self.input_col].T, 4 * (lum[:, self.input_col].T - self.baseline), 0)
        d[self.blue] = np.where(vis[:, self.blue_col].T, 4 * (v[:, self.blue_col, 2].T - self.baseline), 0)
        d[self.green] = np.where(vis[:, self.green_col].T, 4 * (v[:, self.green_col, 1].T - self.baseline), 0)
        if corrupt("truncate"):
            keep = int(0.1 * len(self.directions))
            d[self.inputs[keep * 2:]] = 0.0
        return d


# ------------------------------------------------------------- 单步参考更新
def ref_step(W, drive, h0, substeps=SUBSTEPS, alpha=ALPHA, connected=True):
    """h <- (1-a) h + a tanh(W h + u)，参考实现（float64）。"""
    h = np.asarray(h0, dtype=np.float64).copy()
    for _ in range(substeps):
        z = W @ h if connected else np.zeros_like(h)
        h = (1 - alpha) * h + alpha * np.tanh(z + drive)
    return h


# ---------------------------------------------------------------- 具名读出
def upstream_readouts(path=UPSTREAM / "manifest.json"):
    man = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = man.get("readouts", [])
    for r in rows:
        r["index"] = int(r["index"])
    return rows, man.get("motor_interface", "")


SLOT_RULE = [("attack", "MN9", None), ("left", "DNa02", "L"), ("right", "DNa02", "R"),
             ("forward", "DNpe017", None), ("back", "MDN", None)]


def slot_index(rows):
    idx = {}
    for key, cell, side in SLOT_RULE:
        sel = [r["index"] for r in rows if r["type"] == cell and (side is None or r["side"] == side)]
        idx[key] = np.array(sorted(sel), dtype=np.int64)
    return idx


def slot_names(idx, n):
    names = np.full(n, "", dtype=object)
    for k, v in idx.items():
        for i in v:
            names[i] = f"{k}"
    return names


def require_slots(idx):
    """任何动作通道缺细胞都必须显式报错，不得静默返回 0。"""
    miss = [k for k, v in idx.items() if len(np.atleast_1d(v)) == 0]
    if miss:
        raise ValueError(f"动作通道缺少具名细胞: {miss}")
    return True


def raw_activity(state, idx, mask=None):
    require_slots(idx)
    s = np.asarray(state, dtype=np.float64)
    if s.ndim == 2:
        s = s[:, 0]
    out = {}
    for k, v in idx.items():
        vals = s[v]
        if mask is not None:
            vals = vals[mask]
        out[k] = float(np.mean(vals)) if len(vals) else 0.0
    return out


def normalise(raw, scale, mode="B"):
    """mode A=每通道独立标尺(R15 现状) B=共用标尺 C=原始值不缩放。"""
    keys = ("attack", "left", "right", "forward", "back")
    for k in keys:
        v = raw.get(k, None)
        if v is None:
            raise ValueError(f"缺少通道 {k}，不得静默补 0")
        if not np.isfinite(v):
            raise ValueError(f"通道 {k} 非有限值: {v}")
    if mode == "A" and any(k not in (scale or {}) for k in keys):
        raise ValueError("mode A 需要每通道标尺，缺一个都不许默认 1.0")
    if mode != "C" and (not scale or "common" not in scale and mode == "B"):
        raise ValueError("mode B 需要共用标尺")
    out = {}
    for k in keys:
        v = raw[k]
        if mode == "C":
            s = 1.0
        elif mode == "A":
            s = float(scale[k])
        else:
            s = float(scale["common"])
        if s == 0 or not np.isfinite(s):
            raise ValueError(f"标尺非法: {k}={s}")
        out[k] = float(np.clip(v / s, 0.0, 1.0))
    return out


def decode(raw, scale, mode="B", turn=None, move=None, attack_thresh=ATTACK_THRESH):
    """预注册 R16 规则：turn=R-L(右为正)，move=F-B，attack=1[A>=0.5]。"""
    nm = normalise(raw, scale, mode)
    if corrupt("action"):
        nm = dict(nm)
        nm["left"], nm["right"] = nm["right"], nm["left"]
    if turn is None:
        turn = nm["right"] - nm["left"]
    if move is None:
        move = nm["forward"] - nm["back"]
    fire = 1.0 if nm["attack"] >= attack_thresh else 0.0
    return dict(turn=float(np.clip(turn, -1, 1)), move=float(np.clip(move, -1, 1)),
                attack=fire, norm=nm)


def mirror_swap(raw):
    r = dict(raw)
    r["left"], r["right"] = raw.get("right", 0.0), raw.get("left", 0.0)
    return r


def load_scale(path=Path(r"D:\doom\code\rounds\2026-12-07-fly-brain-live\data\named_scale.npz")):
    z = np.load(path, allow_pickle=False)
    d = {k: float(z[k]) for k in z.files}
    d["common"] = max(d.get(k, 0.0) for k in ("attack", "left", "right", "forward", "back"))
    return d


# ------------------------------------------------------------ 生产侧网络
_PROD = {}


def prod_net(readout="vnc", baseline=NEUTRAL, gain=None):
    """取生产网络（ColourConnectome）。named-only 模式下不读训练读出权重。

    baseline 显式传 NEUTRAL(96/255)：R15 的可视化入口（viz.Brain）用的就是这个值，
    而 ColourConnectome 的默认值是 0.5，两者相差 4*(linear(96/255)-linear(0.5))=0.388
    的常量注入偏置。R16 以 UI 实际用法为准，并在 T03 记录该差异来源。
    """
    import sys
    if str(R14) not in sys.path:
        sys.path.insert(0, str(R14))
    if str(R13) not in sys.path:
        sys.path.insert(0, str(R13))
    from colour_controller import ColourConnectome
    key = (readout, baseline)
    if key in _PROD:
        return _PROD[key]
    net = ColourConnectome(ROOT, readout=readout, baseline=baseline)
    if corrupt("gain"):
        net.gain = net.gain * 10
    _PROD[key] = net
    return net


def load_columns(arr, meta):
    """生产侧的列号（含 L1/L2/L3 推断）只作为“被测对象”使用，参考侧公式独立。"""
    import sys
    if str(R13) not in sys.path:
        sys.path.insert(0, str(R13))
    from controller import infer_lamina_columns  # 仅取列号，不取权重
    return infer_lamina_columns(arr, meta["type"])


# ---------------------------------------------------------------- 眼柱几何
def eye_directions(root=ROOT):
    z = np.load(Path(root) / "eye_directions.npz", allow_pickle=False)
    n = int(z["left_column"].max()) + 1
    n = max(n, int(z["right_column"].max()) + 1)
    d = np.zeros((n, 3), np.float32)
    for side in ("left", "right"):
        d[z[f"{side}_column"]] = z[f"{side}_direction"]
    return d, z


def azimuth_deg(directions):
    return np.degrees(np.arctan2(directions[:, 1], directions[:, 0]))