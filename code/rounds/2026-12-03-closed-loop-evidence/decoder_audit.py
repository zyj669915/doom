"""Independent arithmetic check of the unchanged upstream BCI class."""
import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
BCI=HERE.parent/'2026-12-03-frozen-descending-loop'
sys.path.insert(0,str(BCI))
from upstream_bci import NeuralControls

READOUTS=[dict(index=i, type=kind, side=side, body_id=body) for i,(kind,side,body) in enumerate([
    ('DNp20','R',10059), ('DNp20','L',10162), ('DNpe017','L',10527), ('DNpe017','R',555871)])]
DT=.1


def check(upstream=None):
    vendor=(BCI/'upstream_bci.py').read_bytes()
    provenance=dict(vendored_sha256=hashlib.sha256(vendor).hexdigest(), local_git_compared=False)
    if upstream:
        text=subprocess.check_output(['git','-C',str(upstream),'show','71ecf53:doom/engine.py'])
        cls=lambda src: next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='NeuralControls')
        assert ast.dump(cls(vendor))==ast.dump(cls(text)), 'Extracted class differs from pinned source'
        provenance.update(local_git_compared=True, upstream_sha256=hashlib.sha256(text).hexdigest(),
                          upstream_commit=subprocess.check_output(['git','-C',str(upstream),'rev-parse','71ecf53']).decode().strip())
    cases=[('零尖峰',[0,0,0,0],False),('右侧高',[5,0,0,0],False),('左侧高',[0,5,0,0],False),
           ('双侧平衡',[3,3,0,0],False),('双移动细胞高',[0,0,8,9],False),('单个移动尖峰',[0,0,1,0],False),
           ('后一窗零尖峰',[0,0,0,0],True),('右转限幅',[30,0,0,0],False),('左转限幅',[0,30,0,0],False)]
    checks=[]
    memory=[0.]*4
    for label,counts,carry in cases:
        if not carry:
            decoder=NeuralControls(READOUTS,mode='bci')
            memory=[0.]*4
        alpha=math.exp(-DT/.1)
        memory=[alpha*old+(1-alpha)*(count/DT) for old,count in zip(memory,counts,strict=True)]
        expected=[max(-6.,min(6.,.12*(memory[0]-memory[1]))),
                  max(0.,min(20.,.4*(memory[2]+memory[3]))),bool(counts[2] or counts[3])]
        val=decoder.decode(np.asarray(counts),DT)
        actual=[val['turn'],val['forward'],val['attack']]
        np.testing.assert_array_equal(actual,expected)
        np.testing.assert_array_equal(decoder.rates,memory)
        checks.append(dict(label=label, counts=counts, carry_previous=carry, rates=memory, actual=actual, expected=expected, passed=True))
    return dict(provenance=provenance, body_ids=READOUTS, window_s=DT, tau_s=.1,
                turn_gain=.12, turn_clip=[-6,6], forward_gain=.4, forward_clip=[0,20], cases=checks)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--upstream',type=Path)
    o=p.parse_args()
    with o.out.open('x',encoding='utf-8') as f:
        json.dump(check(o.upstream),f,ensure_ascii=False,indent=2)
