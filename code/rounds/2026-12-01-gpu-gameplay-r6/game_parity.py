"""CPU/GPU action parity and a check against the frozen R5 outcomes."""
import argparse
import json
from pathlib import Path

import numpy as np


def read(path):
    with path.open(encoding="utf-8") as file:
        return {episode["layout"]["angle"]: episode for episode in map(json.loads, file)}


def compare(cpu, gpu, r5):
    protocol = json.loads(Path(__file__).with_name("protocol.json").read_text())
    old = {}
    for scale in (18, 24, 30):
        with (r5 / f"doom_runs/episode_neural{scale}.json").open(encoding="utf-8") as file:
            old.update({episode["target_deg"]: episode for episode in json.load(file)["results"]})
    expected = set(protocol["r5_angles"])
    assert set(cpu) == set(gpu) == set(old) == expected
    comparisons = []
    for angle in sorted(expected):
        a, b = cpu[angle], gpu[angle]
        assert len(a["rows"]) == len(b["rows"]) == 30
        delta = lambda name: max(abs(x[name] - y[name]) for x, y in zip(a["rows"], b["rows"]))
        action = delta("turn")
        bearing = delta("bearing")
        heading = delta("error_deg")
        historic_final = max(abs(abs(old[angle]["final_error_deg"]) - r["final_error_deg"]) for r in (a, b))
        comparisons.append({
            "target_deg": angle, "cpu_success": a["success"], "cuda_success": b["success"],
            "historic_success": old[angle]["success"], "cpu_final": a["final_error_deg"],
            "cuda_final": b["final_error_deg"], "max_bearing_delta_deg": bearing,
            "max_action_delta_deg": action, "max_heading_delta_deg": heading,
            "historic_final_abs_delta_deg": historic_final,
            "pass": bool(a["success"] and b["success"] and old[angle]["success"]
                         and bearing <= protocol["max_bearing_deg"] and action <= protocol["max_action_delta_deg"]
                         and heading <= protocol["max_heading_error_delta_deg"]
                         and historic_final <= protocol["max_heading_error_delta_deg"]),
        })
    return dict(passed=all(item["pass"] for item in comparisons), comparisons=comparisons)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu", type=Path)
    parser.add_argument("gpu", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--r5", type=Path, default=Path("/root/doom/diagnostics/2026-12-01-full-vision-r5"))
    args = parser.parse_args()
    gate = compare(read(args.cpu), read(args.gpu), args.r5)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(gate, file, indent=2)
    if not gate["passed"]:
        raise SystemExit("locked behavior parity failed")
