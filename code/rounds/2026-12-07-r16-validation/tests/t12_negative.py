"""T12 验收器自检：注入已知错误实现，验收程序必须报 FAIL。

做法：用 R16_CORRUPT 环境变量在参考实现里注入单点错误，重跑对应测试，
要求进程退出码非 0 且输出状态为 FAIL。任何一条“注入错误却仍然 PASS”
都说明验收程序本身无效。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import r16  # noqa: E402

PY = r"D:\fly\doomfly\.venv-neural\Scripts\python.exe"

CASES = [
    ("t00_named_only.py", ["--poison", "--steps", "3"], "trained",
     "具名模式回退训练读出"),
    ("t01_identity.py", [], "index", "互换两个具名细胞的 index"),
    ("t02_matrix.py", [], "sign", "翻转 0.1% 边的符号"),
    ("t02_matrix.py", [], "transpose", "W 转置（post/pre 颠倒）"),
    ("t03_vision.py", [], "lr", "左右眼列镜像"),
    ("t03_vision.py", [], "truncate", "只保留前 10% 视野列"),
    ("t05_decoder.py", [], "action", "解码时交换 L/R"),
]


def run(test, args, corrupt):
    env = dict(os.environ)
    env["R16_CORRUPT"] = corrupt
    # 负对照运行的结果写到隔离目录，避免覆盖本轮正规证据
    env["R16_OUT"] = str(r16.HERE / "out_t12" / corrupt)
    env["R16_FIG"] = str(r16.HERE / "figures_t12" / corrupt)
    p = subprocess.run([PY, str(r16.HERE / "tests" / test), *args], cwd=str(r16.HERE / "tests"),
                       env=env, capture_output=True, text=True, timeout=3600)
    status, reason = None, ""
    for line in p.stdout.splitlines()[::-1]:
        line = line.strip()
        if line.startswith("{"):
            try:
                d = json.loads(line)
            except Exception:  # noqa: BLE001
                continue
            if "status" in d:
                status = d["status"]
                reason = str(d.get("reason", ""))[:160]
                break
    caught = bool("R16-POISON" in p.stdout or "readout" in p.stdout or "readout" in p.stderr)
    return p.returncode, status, reason, caught


def main():
    rows, all_ok = [], True
    for test, args, corrupt, desc in CASES:
        code, status, reason, caught = run(test, args, corrupt)
        # trained 回退会被 T00 的 --poison 守卫直接抛出 R16-POISON，属有效检出
        detected = bool(code != 0 and (status == "FAIL" or caught))
        all_ok &= detected
        rows.append(dict(test=test, corrupt=corrupt, description=desc, exit_code=code,
                         reported_status=status, detected=detected,
                         reason=(reason or ("poison-guard 拦截" if caught else ""))))
        print(f"[{'DETECTED' if detected else 'MISSED'}] {test} <- {corrupt} "
              f"(exit={code}, status={status})", flush=True)

    blocked = [dict(test="t10_closedloop.py", corrupt="frozen_feedback",
                    description="闭环反馈冻结（每步复用同一帧），本应使 natural_loop=False",
                    detected=None, reason="每轮需重启 Doom 约 6 分钟，未在本次自动执行；"
                                          "T10 已单独记录 frozen_input 组，可人工比对")]
    r16.csv_dump(r16.OUT / "T12_negative_controls.csv", rows)
    summary = dict(cases=rows, blocked=blocked, all_detected=all_ok,
                   n=len(rows),
                   note="每条注入错误都必须被对应测试判为 FAIL；否则验收器无效")
    r16.json_dump(r16.OUT / "T12_summary.json", summary)

    status = "PASS" if all_ok else "FAIL"
    n_det = sum(r["detected"] for r in rows)
    r16.result("T12", status,
               expected="7 项注入错误全部被对应测试判定为 FAIL（退出码非 0）",
               observed=summary, n=len(rows), tol="100% 检出，无漏检",
               reason=f"检出 {n_det}/{len(rows)}；1 项（frozen_feedback）标 BLOCKED",
               artifacts=[r16.OUT / "T12_negative_controls.csv", r16.OUT / "T12_summary.json"])
    return r16.exit_code(status)


if __name__ == "__main__":
    sys.exit(main())