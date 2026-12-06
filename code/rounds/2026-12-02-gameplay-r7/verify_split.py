"""Confirm protected scene identities and the retained pilot training bank."""
from dataclasses import asdict
import json
from pathlib import Path
import sys

from settings import P
from train import dump, geometry, splits


def run(raw):
    banks={seed:splits(seed) for seed in P["training_seeds"]}
    first= next(iter(banks.values()))
    assert all(b["validation"]==first["validation"] and b["test"]==first["test"]
               for b in banks.values())
    names=["train","validation","test"]
    combined={"train":[case for b in banks.values() for case in b["train"]],
              "validation":first["validation"],"test":first["test"]}
    keys={name:{geometry(case) for case in cases} for name,cases in combined.items()}
    seeds={name:{case.seed for case in cases} for name,cases in combined.items()}
    actual={}
    for left,right in [("train","validation"),("train","test"),("validation","test")]:
        pair=f"{left}_{right}"
        actual[pair]={"geometry_overlap":len(keys[left]&keys[right]),
                      "game_seed_overlap":len(seeds[left]&seeds[right])}
        assert actual[pair]=={"geometry_overlap":0,"game_seed_overlap":0}
    old=json.loads((raw/"ppo_pilot/split.json").read_text())["train"]
    assert old==[asdict(case) for case in first["train"]]
    dump(raw/"split_integrity.json",{"names":names,"disjoint":actual,
         "training_pilot_unchanged":True,"shared_across_seeds":True,
         "counts":{name:len(values) for name,values in combined.items()},
         "native":"same stock maps deliberately, separate game seeds, no geometry claim"})


if __name__=="__main__":
    run(Path(sys.argv[1]))
