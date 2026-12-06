"""R15 diagnostic: replay the frozen R14 Doom readout with a longer horizon.

The original R14 evaluation allowed 30 action steps; under the old actuator every
step covered ~19 units regardless of the commanded magnitude, so the horizon was
effectively much longer in distance. With the proportional actuator the same
network covers ~5 units per step and needs more steps to reach the same goal.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arena import Layout
from colour_controller import ColourConnectome
from experiment import evaluate, summary


def main(source, output, horizon, condition):
    original = json.loads((source / "report.json").read_text(encoding="utf-8"))
    p = original["settings"]
    cases = [Layout(**r["layout"]) for r in original["results"]["normal"]["outcomes"]]
    net = ColourConnectome(p["root"], readout=p["readout"], baseline=96 / 255, colour=not p["grayscale"])
    weights = np.load(source / "readout.npz")["weight"]
    output.mkdir(parents=True, exist_ok=True)
    args = SimpleNamespace(engine="doom", output=output, steps=p["steps"], horizon=horizon)
    result = evaluate(net, weights, args, cases, condition)
    result["summary"] = summary(result)
    (output / f"report_{condition}_{horizon}.json").write_text(
        json.dumps(dict(settings=dict(horizon=horizon, condition=condition), result=result), indent=2),
        encoding="utf-8")
    print(condition, horizon, result["summary"], flush=True)
    for o in result["outcomes"]:
        t = o["track"]
        print(f"  {o['layout']['name']} arrived={o['arrived']} min_d={min(r['distance'] for r in t):.1f} "
              f"final_d={t[-1]['distance']:.1f} motion={sum(r['motion'] for r in t):.1f}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--horizon", type=int, default=90)
    p.add_argument("--condition", default="normal")
    a = p.parse_args()
    main(a.source, a.output, a.horizon, a.condition)