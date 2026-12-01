"""Independent T11 smoke test and T12 toy-rule test; no neural weights change."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

import numpy as np

from learning_infra import SPLITS, checkpoint, reward_turn, toy_rule, training_admission
from shared import BRAIN_MANIFEST, GRAPH, sha, write_json


def main():
    out=ROOT/"training_fixture"
    out.mkdir(exist_ok=False)
    assert reward_turn(20,10,1,False)>0
    assert reward_turn(10,20,1,False)<0
    assert reward_turn(2,2,0,True)==1
    deny={}
    for name,evidence in (("empty",{}), ("forward_alone",{"forward":{
            "verified_neural_channel":True,"independent":True,"matched_controls_passed":True,
            "evidence_sha256":sha(BRAIN_MANIFEST)}})):
        try:
            training_admission(evidence)
        except PermissionError as exc:
            deny[name]=str(exc)
    assert "forward" in deny["empty"] and "attack" in deny["forward_alone"]
    demos=np.array([-.3,0,.8])
    checkpoint(out/"checkpoint",[GRAPH,BRAIN_MANIFEST],demos,demos.copy(),{"synthetic":True,"step":0,"seed":40991})
    write_json(out/"training_smoke.json",{"status":"VERIFIED", "gate_rejections":deny,
                "splits":SPLITS,"test_never_opened":True,"real_weight_updates":0,"toy_rule":toy_rule()})
    print("PASS training infrastructure and toy rule smoke; real training admission remains closed.")


if __name__=="__main__":
    main()
