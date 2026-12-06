"""Prove that the arena tasks and scoring are live, with evaluator-only controls."""
import json
import math
from pathlib import Path
import sys

import numpy as np

from arena import Arena, COMBAT, NAVIGATION, NATIVE, TRACKING, cases, make_map, wrap_angle


def probe(run):
    run.mkdir(parents=True,exist_ok=False)
    bank=cases(70000,(*COMBAT,*NAVIGATION,*TRACKING,*NATIVE),1,"probe")
    result=[]
    for i,case in enumerate(bank):
        game=Arena(case,make_map(case,run/"wads"),run,i,case.track)
        try:
            initial=game.previous
            checks=[]
            stimulus_counts=[]
            for tick in range(105):
                state=game.previous
                err=state["error_deg"]
                distance=state["range"]
                turn=float(np.clip(-.7*(err or 0),-6,6))
                fire=bool(err is not None and abs(err)<3 and not case.track)
                advance=24. if distance is not None and distance>95 and abs(err)<8 and not case.track else 0.
                if case.kind in NAVIGATION:
                    waypoint=(275,64+case.offset) if case.kind=="corridor" else (224,102+case.offset)
                    if state["x"]<waypoint[0]:
                        heading=math.degrees(math.atan2(waypoint[1]-state["y"],waypoint[0]-state["x"]))
                        if state["x"]<130 and state["y"]<waypoint[1]-14:
                            heading=90
                        rel=wrap_angle(heading-state["yaw"])
                        turn=float(np.clip(-.8*rel,-6,6))
                        advance=24. if abs(rel)<22 else 0.
                        fire=False
                if case.kind=="active":
                    turn,advance,fire=0.,0.,False
                if case.track:
                    advance=0.
                _,_,done,score=game.step((turn,advance,0.,float(fire)))
                checks.append(score)
                if case.kind=="occlusion" and not done:
                    frame=game.frame()
                    stimulus_counts.append([bool(score["scripted_cover"]),
                                            int(np.count_nonzero(frame.min(axis=2)>225))])
                if done:
                    break
            states={"kind":case.kind,"initial":initial,"final":checks[-1],
                    "ticks":len(checks),"visible_ticks":sum(r["visible"] for r in checks),
                    "decoy_ticks":sum(r["decoy_error"] is not None for r in checks),
                    "range_span":max((r["range"] for r in checks if r["range"] is not None),default=0)-
                    min((r["range"] for r in checks if r["range"] is not None),default=0),
                    "collisions":sum(r["collision"] for r in checks),
                    "clipped":sum(r["scripted_cover"] for r in checks),
                    "bright_pixels":stimulus_counts}
            result.append(states)
            print(case.kind,states["final"]["kills"],states["final"]["hp"],states["final"]["success"],flush=True)
        finally:
            game.close()
    (run/"smoke.json").write_text(json.dumps(result,indent=2),encoding="utf-8")


if __name__=="__main__":
    probe(Path(sys.argv[1]))
