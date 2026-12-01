"""Verify critical anatomy, game actions, data protection, and seal deliverables."""
import csv
import difflib
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT))
import numpy as np
from shared import BRAIN_MANIFEST, COLUMN, FROZEN, GRAPH, LATEST, MAIN, REFERENCE, VENDOR, arm, read, sha, write_json


def readcsv(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def git(path,*args):
    return subprocess.check_output(["git","-C",str(path),*args],encoding="utf-8").strip()


def verify_closed_loop(label):
    out=OUT/"runs"/label
    logs=readcsv(out/"actions.csv")
    summary=read(out/"game_summary.json")
    for episode in summary["episodes"]:
        if episode["mode"]!="real" or episode["status"]!="VALID":
            continue
        seed=episode["seed"]
        same=[r for r in logs if r["mode"]=="real" and int(r["seed"])==seed]
        with np.load(out/f"{seed}_real_neural.npz",allow_pickle=False) as f:
            counts, retina = f["counts"],f["retina"]
        assert counts.shape==(14,166700) and retina.shape==(14,3335)
        trial = arm("D","readout").MeasuredReadout(read(BRAIN_MANIFEST),None,166700)
        actions=[trial.decode(x,.1)["turn"] for x in counts]
        assert np.allclose(actions,[float(r["turn_cmd"]) for r in same],rtol=0,atol=1e-14)
        assert np.array_equal(counts.sum(axis=1),[int(r["total_spikes"]) for r in same])
        heading = [episode["first"]["heading_deg"],*(float(r["heading_deg"]) for r in same)]
        assert max(abs(((heading[k+1]-heading[k])+180)%360-180+actions[k]) for k in range(14))<.02
    return {"net_turn_reconstructed_from_raw_counts":True,"summary_status":summary["status"],
            "valid_episodes":sum(e["status"]=="VALID" for e in summary["episodes"]),
            "valid_real":sum(e["mode"]=="real" and e["status"]=="VALID" for e in summary["episodes"]),
            "real_successes":sum(e["mode"]=="real" and bool(e.get("success")) for e in summary["episodes"])}


def patch_manifest(inherited,graph_hash):
    archive={}
    for proto,root in (("A",COLUMN),("D",FROZEN)):
        d=OUT/f"copies/arm_{proto}/live"
        archive[proto]={x.name:sha(x) for x in d.glob("*.py")}
        assert all(value==sha(root/f"copies/arm_{proto}/live"/name) for name,value in archive[proto].items())
    for name in ("legacy_resources.py","resource_monitor.py","column_mapping.json"):
        assert sha(OUT/name)==sha(FROZEN/name)
    differences={}
    for name in ("brain.py","loop.py"):
        a=(OUT/"copies/arm_A/live"/name).read_text(encoding="utf-8")
        b=(OUT/"copies/arm_D/live"/name).read_text(encoding="utf-8")
        target=OUT/("baseline_"+Path(name).stem+".patch")
        body="".join(difflib.unified_diff(a.splitlines(keepends=True),b.splitlines(keepends=True),
                        "a/code/live/"+name,"b/code/live/"+name))
        with target.open("x",encoding="utf-8",newline="\n") as f:
            f.write(body)
        differences[name]=target.name
    write_json(OUT/"PATCH_MANIFEST.json",{"isolation":"standalone diagnostic sources; upstream read-only",
        "baseline_source_sha256":archive,"patch_files":differences,"architecture_changes":
        {"gain":"loop passes gain_scalar times retina.rgain","wakeup":"nonzero stimulus or nonstatic state enters active set",
         "monitor":"inherited immutable snapshots with original stop thresholds",
         "original_room":"Doom engine starts at action-ready tic 14; no neural change"},
        "monitor_sha256":sha(OUT/"resource_monitor.py"),"graph_sha256":graph_hash,
        "parent_evidence":inherited})


def main():
    inherited={}
    for base in (MAIN/"diagnostics/2026-11-30-lif-oracle",COLUMN,FROZEN,LATEST):
        f=base/("baseline_manifest.json" if base.name.endswith("lif-oracle") else "manifest.json")
        m=read(f)
        entries=m.get("artifacts_sha256",m.get("diagnostic_artifact_sha256",m.get("files")))
        for item,rec in entries.items():
            expected=rec["sha256"] if isinstance(rec,dict) else rec
            assert sha(base/item)==expected.lower(),str(base/item)
        inherited[base.name]={"manifest_sha256":sha(f),"verified_files":len(entries)}
    protected={}
    for path,data in read(FROZEN/"manifest.json")["protected_files"].items():
        p=Path(path)
        if "sha256" in data:
            assert sha(p)==data["sha256"],path
            protected[path]={"sha256":data["sha256"],"matches_prior":True}
        else:
            # The official large feather was not independently rehashed in that seal.
            protected[path]={"identity_and_size_logged_upstream":True,"sha256_recomputed_this_round":False}
    git_info={}
    for tag,base in (("main",MAIN),("runtime",VENDOR),("upstream",REFERENCE)):
        past=(OUT/f"{tag}-before.txt").read_text(encoding="utf-8-sig").strip()
        current=git(base,"status","--porcelain=v1","--untracked-files=all","--",".",
                    ":(exclude)diagnostics/2026-11-30-continuous-dev")
        assert current==past,str(base)
        git_info[tag]={"head":git(base,"rev-parse","HEAD"),"status_matches_before":True}
    audit=read(OUT/"runs/audit_pair/pair6_audit.json")
    assert audit["classification"]=="B" and [x["mi1_index"] for x in audit["targets"]]==[29998,31250]
    for c in audit["targets"]:
        assert len(c["l1_edges"])==1 and c["archived_queues"]
        assert all(sum(a["source_events"].values())==0 for a in c["archived_queues"])
    assert len(read(OUT/"capture_parity.json"))==4
    dyn=read(OUT/"runs/local_dynamics/dynamics_pilot.json")
    assert len(dyn["numerics"])==4 and all(x["status"]=="PASS" for x in dyn["numerics"])
    assert dyn["passing_columns"]=={"mi1":1,"tm3":0}
    matches={k:verify_closed_loop(k) for k in ("game_pilot","arena_verified")}
    assert [x["valid_real"] for x in matches.values()]==[1,2]
    assert not any(x["real_successes"] for x in matches.values())
    assert read(OUT/"training_fixture/training_smoke.json")["real_weight_updates"]==0
    patch_manifest(inherited,audit["graph_sha256"])
    jobs={}
    for p in sorted((OUT/"runs").glob("*/process.json")):
        x=read(p)
        mon=x["monitor"]
        jobs[x["job"]]={"status":x["status"],"s":x["elapsed_s"],"budget":x["budget"],
                        "stop_requested":mon["stop_requested"],"peak_tree_rss_bytes":mon["peak_tree_rss_bytes"],
                        "peak_tree_private_commit_bytes":mon["peak_tree_private_commit_bytes"]}
    docs=("DEVELOPMENT_REPORT.md","TASK_STATUS.md","PATCH_MANIFEST.json","DYNAMICS_RESULTS.md","READOUT_RESULTS.md",
          "GAMEPLAY_BENCHMARK.md","TRAINING_PLAN.md","NEXT_DECISION.md","commands.txt")
    assert all((OUT/x).is_file() for x in docs)
    artifacts={str(x.relative_to(OUT)):sha(x) for x in OUT.rglob("*") if x.is_file() and x.name!="manifest.json"}
    write_json(OUT/"manifest.json",{"run_id":OUT.name,"timezone":"Asia/Shanghai","parent_runs":inherited,
        "worktrees":git_info,"protected_assets":protected,"jobs":jobs,"dt_ms":.1,"ms_per_neural_frame":100,
        "verification":{"original_phase_confirmatory":"UNVERIFIED","path_capture_native_parity":"VERIFIED","game":matches,
                       "status_forward_attack_learning_gate":"FAILED","topology_execution":"NOT_RUN"},
        "deliverables":[*docs,"manifest.json"],"dependencies":{k:version(k) for k in ("numpy","numba","vizdoom","pyarrow")},
        "artifacts_sha256":artifacts})
    print("PASS preserved parents, asset and Git checks, numerical and game validation across",len(artifacts),"artifacts")


if __name__=="__main__":
    main()
