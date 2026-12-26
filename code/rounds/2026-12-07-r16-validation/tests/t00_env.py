"""T00 环境冻结 + named-only 隔离。

证据：baseline/environment.json、baseline/changes.diff、baseline/commands.txt、
      logs/T00_*.log、out/T00.json、out/T00_named_only.npz
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "baseline"
PY = sys.executable


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=str(HERE.parent))
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def git(*args):
    code, out = run(["git", "-C", r"D:\doom", *args])
    return out.strip()


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    LOGS = HERE.parent / "logs"

    env = dict(
        test="T00", run_id=time_id(),
        python=sys.version.replace("\n", " "),
        executable=PY,
        platform=platform.platform(),
        machine=platform.machine(),
        cpu=platform.processor(),
        numpy=np.__version__,
        scipy=__import__("scipy").__version__,
        vizdoom=__import__("vizdoom").__version__,
    )
    import vizdoom
    env["doom_game"] = "freedoom2.wad"
    env["screen"] = "320x240 RGB24"
    env["engine_ticks_per_action"] = 3
    env["neural_substeps_per_frame"] = r16.SUBSTEPS
    env["neural_alpha"] = float(r16.ALPHA)
    env["neural_gain"] = r16.GAIN
    env["min_contacts"] = r16.MIN_CONTACTS
    env["random_seeds"] = dict(t00=0, t03=3107, t04=4109, t05=5101, t06=6101,
                               t07=7103, t08=8107, t09=9109, t10=10103, t11=11107)

    env["git_commit"] = git("rev-parse", "HEAD")
    env["git_branch"] = git("rev-parse", "--abbrev-ref", "HEAD")
    env["git_status_count"] = len([l for l in git("status", "--porcelain").splitlines() if l.strip()])
    diff = git("diff")
    (BASE / "changes.diff").write_text(diff + "\n", encoding="utf-8")
    env["git_diff_bytes"] = len(diff)

    files = {
        "compiled/manifest.json": r16.ROOT / "compiled/manifest.json",
        "compiled/csr_indptr.bin": r16.ROOT / "compiled/csr_indptr.bin",
        "compiled/csr_indices.bin": r16.ROOT / "compiled/csr_indices.bin",
        "compiled/csr_count.bin": r16.ROOT / "compiled/csr_count.bin",
        "compiled/neuron_sign.bin": r16.ROOT / "compiled/neuron_sign.bin",
        "eye_directions.npz": r16.ROOT / "eye_directions.npz",
        "upstream/manifest.json": r16.UPSTREAM / "manifest.json",
        "named_scale.npz": Path(r"D:\doom\code\rounds\2026-12-07-fly-brain-live\data\named_scale.npz"),
        "readout.npz(trained,仅对照)": Path(r"D:\doom\code\rounds\2026-12-06-doom-vision-r14\actual_doom_train\readout.npz"),
    }
    env["inputs"] = {k: dict(path=str(p), bytes=p.stat().st_size, sha256=r16.sha256_file(p))
                     for k, p in files.items() if p.exists()}
    env["missing_inputs"] = [k for k, p in files.items() if not p.exists()]
    r16.json_dump(BASE / "environment.json", env)

    # ---- named-only 隔离：普通跑 + 毒化跑 ----
    rows = [
        ["# R16 实际运行命令（Windows, pwsh）", ""],
        ["python t00_env.py", "环境冻结 + named-only 隔离"],
        ["python t00_named_only.py --steps 10 --tag plain", "无训练读出的具名模式"],
        ["python t00_named_only.py --steps 10 --poison", "毒化 readout.npz 后仍须成功"],
        ["python t01_identity.py", "身份/索引全量校验"],
        ["python t02_matrix.py", "独立重构稀疏矩阵"],
        ["python t03_vision.py", "视觉注入映射"],
        ["python t04_dynamics.py", "单步 oracle + 传播因果"],
        ["python t05_decoder.py", "解码适配器"],
        ["python t06_engine.py", "真实引擎动作方向"],
        ["python t07_calibration.py", "标定与左右偏置"],
        ["python t08_okr.py", "视动反应"],
        ["python t09_behaviour.py", "单侧激活/自由运动"],
        ["python t10_closedloop.py", "闭环因果"],
        ["python t11_baseline.py", "未训练基线"],
        ["python t12_negative.py", "验收器自身负对照"],
    ]
    r16.csv_dump(BASE / "commands.csv", [dict(command=a, note=b) for a, b in rows])

    code1, out1 = run([PY, str(HERE / "t00_named_only.py"), "--steps", "10", "--tag", "plain"])
    (LOGS / "T00_named_only_plain.log").write_text(out1, encoding="utf-8")
    code2, out2 = run([PY, str(HERE / "t00_named_only.py"), "--steps", "10", "--poison"])
    (LOGS / "T00_named_only_poison.log").write_text(out2, encoding="utf-8")

    def parse(text):
        for line in reversed(text.strip().splitlines()):
            line = line.strip()
            if line.startswith("{"):
                try:
                    return json.loads(line)
                except json.JSONDecodeError:
                    continue
        return None

    rec1, rec2 = parse(out1), parse(out2)
    ok = bool(rec1 and rec2 and code1 == 0 and code2 == 0
              and rec1["state_sha16"] == rec2["state_sha16"] and rec1["finite"] and rec2["finite"])
    # 具名模式不应读 trained 权重的证据：源码里没有 readout 引用
    grep_hits = []
    for f in ("tests/t00_named_only.py", "r16.py"):
        txt = (HERE.parent / f).read_text(encoding="utf-8")
        grep_hits += [f"{f}:{i+1}" for i, l in enumerate(txt.splitlines()) if "readout.npz" in l]
    r16.json_dump(r16.OUT / "T00_named_only.npz.json",
                  dict(plain=rec1, poison=rec2, codes=[code1, code2], sha_match=bool(rec1 and rec2 and rec1["state_sha16"] == rec2["state_sha16"])))

    status = "PASS" if ok and rec1["max_abs"] > 0 else "FAIL"
    r16.result("T00", status,
               expected="环境参数完整落盘；named-only 不加载 trained 读出即跑通，毒化后状态哈希不变",
               observed=dict(plain_sha=rec1 and rec1["state_sha16"], poison_sha=rec2 and rec2["state_sha16"],
                             max_abs=rec1 and rec1["max_abs"], codes=[code1, code2], source_readout_refs=grep_hits),
               n=2, tol="状态哈希完全一致", reason="" if ok else "具名入口与毒化入口结果不一致或异常",
               artifacts=[BASE / "environment.json", LOGS / "T00_named_only_poison.log"])
    return r16.exit_code(status)


def time_id():
    import time
    return time.strftime("%Y%m%dT%H%M%S")


if __name__ == "__main__":
    sys.exit(main())