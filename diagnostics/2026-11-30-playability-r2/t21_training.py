"""T21: audit the inherited training admission and test a hardened gate."""
from __future__ import annotations

import hashlib
from pathlib import Path

from shared import write_json
import learning_infra
from training_gate_v2 import training_admission_v2


def _sha(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(out, check):
    results = {}

    # 1) Does the inherited gate accept a stub with a non-existent hash?
    stub = {ch: {"verified_neural_channel": True, "independent": True,
                 "matched_controls_passed": True,
                 "evidence_sha256": "deadbeef" + "0" * 56, "verdict": "INCONCLUSIVE",
                 "run_version": "v0", "files": ["/nonexistent"]} for ch in ("forward", "attack", "turn")}
    try:
        learning_infra.training_admission(stub)
        results["inherited_accepts_stub"] = True
    except PermissionError as e:
        results["inherited_accepts_stub"] = False
        results["inherited_error"] = str(e)

    # 2) Hardened gate fixtures
    ev = Path.cwd() / "evidence"
    ev.mkdir(exist_ok=True)
    (ev / "run.log").write_text("run: turn channel, spike trains, 14 tics\n", encoding="utf-8")
    (ev / "control.log").write_text("control: shuffled, matched amplitude\n", encoding="utf-8")
    files = [str(ev / "run.log"), str(ev / "control.log")]
    hashes = {f: _sha(f) for f in files}
    def make(**over):
        base = {"verified_neural_channel": True, "independent": True,
                "matched_controls_passed": True, "verdict": "PASS",
                "run_version": "r2", "gate_config_sha256": "cfg123",
                "files": files, "files_sha256": hashes}
        base.update(over)
        return base

    good = {c: make() for c in ("turn", "forward", "attack")}
    cases = {"valid": good}
    bad = {c: dict(good[c]) for c in good}
    bad["turn"]["files"] = [str(ev / "missing.log")]
    bad["turn"]["files_sha256"] = {str(ev / "missing.log"): "0" * 64}
    cases["missing_file"] = bad
    bad2 = {c: dict(good[c]) for c in good}
    bad2["turn"]["files_sha256"] = dict(hashes)
    bad2["turn"]["files_sha256"][files[0]] = "1" * 64
    cases["hash_mismatch"] = bad2
    bad3 = {c: dict(good[c]) for c in good}
    bad3["turn"]["verdict"] = "INCONCLUSIVE"
    cases["non_pass_verdict"] = bad3
    bad4 = {c: dict(good[c]) for c in good}
    bad4["turn"]["run_version"] = "old"
    cases["version_mismatch"] = bad4
    bad5 = {c: dict(good[c]) for c in good}
    bad5["turn"]["independent"] = False
    cases["false_boolean"] = bad5

    gate = {}
    for name, evd in cases.items():
        try:
            training_admission_v2(evd, "r2", "cfg123")
            gate[name] = "ADMITTED"
        except PermissionError as e:
            gate[name] = f"BLOCKED: {e}"
    results["hardened_gate"] = gate

    # 3) Local learning-rule fixture (paired vs zero vs reversed reward).
    try:
        toy = learning_infra.toy_rule()
        results["toy_rule"] = {"values": {k: round(float(v), 6) for k, v in toy.items()},
                               "paired_positive": toy["paired_reward"] > 0,
                               "zero_is_zero": toy["zero_reward"] == 0.0,
                               "sign_symmetry": abs(toy["negative_reward"] + toy["paired_reward"]) < 1e-12}
    except Exception as e:  # noqa: BLE001
        results["toy_rule"] = {"error": repr(e)}

    results["conclusion"] = {
        "inherited_gate_verifies_files": False,
        "inherited_gate_verifies_hashes": False,
        "inherited_gate_checks_version": False,
        "inherited_gate_checks_verdict": False,
        "internal_weight_update_allowed": False,
        "reason": "no verified independent forward/attack channel; see T20",
    }
    write_json(out / "training_audit.json", results)
    print(results, flush=True)
