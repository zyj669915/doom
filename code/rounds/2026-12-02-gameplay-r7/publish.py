"""Package review files, launch assets and per-file integrity receipts."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import tarfile
from zipfile import ZipFile, ZIP_DEFLATED

from settings import R5, R6_ROOT


def digest(path):
    with path.open("rb") as stream:
        sha=hashlib.file_digest(stream,"sha256").hexdigest()
    return {"bytes":path.stat().st_size,"sha256":sha}


def commands(raw,path):
    entries=[
        "R7 从 /root/doom 建独立 checkout。",
        "git worktree add -b research/r7-gameplay-training /root/doom-r7 b0fcda2",
        "复用 /root/doom/.venv、R6 .r6-deps、ACC 以及 R5 只读资源。",
        "在 /root/doom-r7/diagnostics/2026-12-02-gameplay-r7 运行。",
        "所有正式 GPU 段由 stage.sh 调用 R6 guard.py，使用 120 分钟总预算及每段上限。",
        "R7 启动先执行 audit_r6.py。R6 种子审计失败后记录重叠并重新核对实际几何。",
        "/root/doom/.venv/bin/python suite.py --pilot /root/doom-r7/runs/ppo_pilot",
        "正式矩阵开始前对原创留出图按实际几何去重，复验同一 2,000 步存档。",
        "以下是守护记录的实际命令与结束状态。",
        "",
    ]
    resources=[*raw.glob("*_resources.jsonl"),*raw.glob("*.resources.jsonl")]
    for evidence in sorted(resources,key=lambda v:v.stat().st_mtime):
        data=[json.loads(x) for x in evidence.read_text().splitlines()]
        start=next((row for row in data if row["event"]=="start"),None)
        if start is None:
            continue
        final=data[-1]
        label=evidence.name.removesuffix("_resources.jsonl").removesuffix(".resources.jsonl")
        entries.extend([f"## {label}",shlex.join(start["command"]),
                        f"{final['event']}={final.get('status',final.get('error',''))} "
                        f"elapsed_s={final['elapsed_s']:.3f}",""])
    entries.extend([
        "汇总：/root/doom/.venv/bin/python report.py ../../runs .",
        "打包：/root/doom/.venv/bin/python publish.py ../../runs . ../../delivery",
        "提交前检查：git status --short、git diff --cached --stat、git diff --cached --check。",
        "原始数据及权重经既有 SSH/SCP 路径同步并核验 SHA-256。",
    ])
    path.write_text("\n".join(entries)+"\n",encoding="utf-8")


def select_assets(raw,delivery):
    assets={}
    chosen=json.loads((raw/"selection_before_test.json").read_text())["candidate"]
    model=Path(chosen["model"]).resolve()
    assert model.is_relative_to(raw.resolve())
    shutil.copyfile(model,delivery/"agent.pt")
    assets["agent.pt"]=delivery/"agent.pt"
    if (raw/"learning_curve.png").is_file():
        assets["assets/learning_curve.png"]=raw/"learning_curve.png"
    if (raw/"park_candidate/results.json").is_file():
        assets["checkpoints/parking_candidate/parking.pt"]=raw/"park_candidate/parking.pt"
    for folder in [raw/"ppo_pilot",*sorted(raw.glob("official_fit_*")),*sorted(raw.glob("extended_*"))]:
        for path in sorted(folder.glob("step_*.pt")):
            assets[f"checkpoints/{folder.name}/{path.name}"]=path
    base=raw/"final_neural_71037"
    for name in ("eval_step_0","eval_step_10000","eval_step_50000"):
        for path in sorted((base/name).glob("*.gif")):
            assets[f"media/{name}/{path.name}"]=path
    for name in ("eval_step_0",f"eval_step_{chosen['steps']}"):
        for path in sorted((raw/"demo_before_after"/name).glob("*.gif")):
            assets[f"media/{name}/{path.name}"]=path
    deployed=raw/"deployment"/f"eval_step_{chosen['steps']}"
    for path in sorted(deployed.glob("*.gif")):
        assets[f"media/deployment/{path.name}"]=path
    for folder in sorted(raw.glob("native_special_*")):
        if not folder.is_dir() or not (folder/"summary.json").is_file():
            continue
        for path in folder.rglob("*"):
            if path.suffix in (".pt",".gif"):
                assets[f"specialist/{folder.name}/{path.relative_to(folder).as_posix()}"]=path
    for path in sorted((base/"wads").iterdir()):
        if path.suffix in (".wad",".acs"):
            assets[f"scenarios/{path.name}"]=path
    return assets,chosen


def make(raw,out,delivery):
    delivery.mkdir(parents=True,exist_ok=False)
    commands(raw,out/"commands.txt")
    asset,chosen=select_assets(raw,delivery)
    raw_name="RAW_EVIDENCE_R7.tar.gz"
    with tarfile.open(delivery/raw_name,"x:gz",compresslevel=3) as bundle:
        bundle.add(raw,arcname="runs")
    source=[p for p in sorted(out.iterdir()) if p.is_file() and
            (p.suffix in (".md",".py",".sh",".csv") or p.name in ("protocol.json","commands.txt"))]
    protected={
        "lobe":R5/"optic_lobe_r5_net.npz","geometry":R5/"eye_directions.npz",
        "compiled_manifest":R5/"compiled/manifest.json",
        "R6_review":R6_ROOT/"delivery/REVIEW_PACKAGE_R6.zip",
        "R6_raw":R6_ROOT/"delivery/RAW_EVIDENCE_R6.tar.gz",
        "R6_learned_policy":R6_ROOT/"runs/gameplay_training/neural_after.pt",
    }
    protected_receipts={key:digest(path) for key,path in protected.items()}
    previous=json.loads((R6_ROOT/"diagnostics/2026-12-01-gpu-gameplay-r6/manifest.json").read_text(encoding="utf-8"))
    for key,item in [("lobe","optic_lobe_r5_net.npz"),("geometry","eye_directions.npz"),
                     ("compiled_manifest","compiled/manifest.json")]:
        assert protected_receipts[key]["sha256"]==previous["inputs"][item],key
    assert protected_receipts["R6_learned_policy"]["sha256"]==previous["review_assets"]["checkpoints/neural_after.pt"]["sha256"]
    package_receipts=dict((name,sha) for sha,name in (
        line.split() for line in (R6_ROOT/"delivery/SHA256SUMS.txt").read_text().splitlines()))
    for key in ("R6_review","R6_raw"):
        assert protected_receipts[key]["sha256"]==package_receipts[protected[key].name],key
    evidence={"round":"R7","inherited":"b0fcda229d27016d62454a9e7d5e5515afe91f36",
              "branch":"research/r7-gameplay-training","protected_baseline":protected_receipts,
              "selected_checkpoint":{k:v for k,v in chosen.items() if k!="model"},
              "raw_archive":{"name":raw_name,**digest(delivery/raw_name)},
              "tracked_files":{p.name:digest(p) for p in source},
              "review_assets":{k:digest(p) for k,p in asset.items()},
              "raw_files":{p.relative_to(raw).as_posix():digest(p) for p in sorted(raw.rglob("*")) if p.is_file()}}
    manifest=out/"manifest.json"
    manifest.write_text(json.dumps(evidence,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    review=delivery/"REVIEW_PACKAGE_R7.zip"
    with ZipFile(review,"x",compression=ZIP_DEFLATED,compresslevel=6) as bundle:
        for p in source+[manifest]:
            bundle.write(p,p.name)
        for name,p in asset.items():
            bundle.write(p,name)
    lines=[f"{digest(p)['sha256']}  {p.name}" for p in (review,delivery/raw_name, delivery/"agent.pt")]
    (delivery/"SHA256SUMS.txt").write_text("\n".join(lines)+"\n",encoding="ascii")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("raw","output","delivery"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    make(args.raw,args.output,args.delivery)
