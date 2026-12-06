"""Inventory the exact experiments and build private review archives."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import sys
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED


def record(path):
    with path.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    return {"bytes": path.stat().st_size, "sha256": digest}


def commands(raw, output):
    lines = [
        "第六轮实际执行命令。以下 Bash 阶段在 /root/doom-r6/diagnostics/2026-12-01-gpu-gameplay-r6。",
        "SSH 使用工作区已有的 autodl 别名。",
        "远端基线检查：git status --short; git rev-parse HEAD; git worktree list; nvidia-smi; free -h; df -h .; lscpu",
        "从 /root/doom 执行：git worktree add -b research/r6-gpu-gameplay /root/doom-r6 d0b7552",
        "主机不动既有 torch/CUDA。ViZDoom 依赖安装到 /root/doom-r6/.r6-deps。",
        "/root/doom/.venv/bin/python -m pip --disable-pip-version-check install --only-binary=:all: "
        "--no-deps --target /root/doom-r6/.r6-deps --timeout 10 --retries 1 vizdoom pygame gymnasium farama-notifications pillow",
        "在 /root/doom-r6 执行：git clone --depth 1 --branch 1.60 https://github.com/ZDoom/acc.git .r6-acc",
        "在 /root/doom-r6 执行：cc -O2 .r6-acc/*.c -o .r6-acc/acc",
        "阶段环境：PYTHONPATH=/root/doom-r6/.r6-deps，PYTHONUNBUFFERED=1，OMP_NUM_THREADS=1，MKL_NUM_THREADS=1。",
        "run_stage.sh 另外设置 OPENBLAS_NUM_THREADS=1。各阶段命令和退出状态来自守护进程启动日志。",
        "",
    ]
    for stage in sorted(raw.glob("*_resources.jsonl"), key=lambda path: path.stat().st_mtime):
        events = [json.loads(line) for line in stage.read_text().splitlines()]
        entries = [e for e in events if e["event"] == "start"]
        if not entries:
            continue
        name = stage.name.replace("_resources.jsonl","")
        terminal = events[-1]
        lines.extend([f"## {name}", shlex.join(entries[0]["command"]),
                      f"{terminal['event']}={terminal.get('status', terminal.get('error',''))} "
                      f"elapsed_s={terminal['elapsed_s']:.3f}", ""])
    lines.extend([
        "游戏门槛：/root/doom/.venv/bin/python game_parity.py ../../runs/r5_cpu/neural.jsonl "
        "../../runs/r5_cuda/neural.jsonl ../../runs/game_parity.json",
        "FlyVis wheel：/root/doom/.venv/bin/python -m pip --disable-pip-version-check download --only-binary=:all: "
        "--no-deps --timeout 8 --retries 1 -d runs/flyvis_setup flyvis==1.2.0",
        "FlyVis 独立装载的 pip 尝试见 runs/flyvis_setup 的命令和日志。",
        "报告生成：/root/doom/.venv/bin/python summarize.py ../../runs .",
        "打包：/root/doom/.venv/bin/python publish_artifacts.py ../../runs . ../../delivery",
        "Git 提交前检查：git status --short; git diff --cached --stat; git diff --cached --check",
        "使用既有 SSH/SCP 通道同步，逐包和逐文件核验 SHA-256。",
    ])
    (output / "commands.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(raw, output, delivery):
    delivery.mkdir(parents=True, exist_ok=False)
    commands(raw, output)
    raw_name = "RAW_EVIDENCE_R6.tar.gz"
    with tarfile.open(delivery / raw_name, "x:gz", compresslevel=3) as bundle:
        bundle.add(raw, arcname="runs")
    source = sorted(path for path in output.iterdir() if path.is_file() and (
        path.suffix in (".py",".sh",".md",".csv") or path.name in ("commands.txt","protocol.json")
    ))
    assets = {}
    for native, display in [
        ("combined/neural_combined_2.gif", "media/combined_neural.gif"),
        ("motion_valid/neural_motion_left_1.gif", "media/motion_left_neural.gif"),
        ("motion_complex/neural_motion_occlusion_1.gif", "media/motion_occlusion_neural.gif"),
        ("gameplay_training/neural_before.gif","media/training_before.gif"),
        ("gameplay_training/neural_after.gif","media/training_after.gif"),
    ]:
        if (raw / native).exists():
            assets[display] = raw / native
    for base in ("graph_fit","gameplay_training"):
        for asset in sorted((raw / base).glob("*.pt")):
            assets[f"checkpoints/{asset.name}"] = asset
    stats = {}
    for log in sorted(raw.glob("*_resources.jsonl")):
        events = [json.loads(line) for line in log.read_text().splitlines()]
        samples = [row for row in events if row["event"] == "sample"]
        if samples:
            stats[log.name] = {
                "samples": len(samples),
                "min_free_gpu_mib": min(int(row["free_gpu_mib"]) for row in samples),
                "min_available_ram_mib": min(int(row["available_ram_mib"]) for row in samples),
                "min_free_disk_gib": min(float(row["free_disk_gib"]) for row in samples),
                "max_gpu_percent": max(int(row["gpu_percent"]) for row in samples),
                "exit": events[-1]["event"],
                "exit_status": events[-1].get("status"),
            }
    manifest = {
        "schema": 1, "round": "R6", "date_cst": "2026-12-02", "branch": "research/r6-gpu-gameplay",
        "base_commit": "d0b7552", "caos_commit": "a9814adeb56749a972274c1ec0803166e0a990a4",
        "inputs": {
            "optic_lobe_r5_net.npz": "974dbb7de79e869eee0640d3736403356109488470afb2e9d4b3e0efda8161ef",
            "eye_directions.npz": "6c76a56546050dc7461ecac7d7ff2608ff1b3190b601b368ebecc89c7461dc64",
            "compiled/manifest.json": "6b77b2e91c4e01baafaea01793d1f22475773af4b479284ac3539bed41f6117e",
        },
        "reports_and_code": {path.name: record(path) for path in source},
        "review_assets": {name: record(path) for name,path in assets.items()},
        "raw_archive": {"name": raw_name, **record(delivery / raw_name)},
        "raw_files": {path.relative_to(raw).as_posix(): record(path) for path in sorted(raw.rglob("*"))
                      if path.is_file()},
        "resource_stage_summary": stats,
        "training_scope": "frozen R5 vision with engineering action head and isolated graph teacher tasks",
        "runtime_python": sys.version.split()[0],
    }
    manifest_file = output / "manifest.json"
    manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    review_name = "REVIEW_PACKAGE_R6.zip"
    with ZipFile(delivery / review_name, "x", compression=ZIP_DEFLATED, compresslevel=6) as bundle:
        for path in [*source, manifest_file]:
            bundle.write(path, path.name)
        for name,path in assets.items():
            bundle.write(path, name)
    verify = [delivery / review_name, delivery / raw_name]
    contents = [f"{record(path)['sha256']}  {path.name}" for path in verify]
    (delivery / "SHA256SUMS.txt").write_text("\n".join(contents) + "\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("delivery", type=Path)
    args = parser.parse_args()
    run(args.raw, args.output, args.delivery)
