"""Verify all raw frames, geometry and acceptance rules for an R26 run."""
from pathlib import Path
import argparse
import json
import math
from PIL import Image
from enemy_cases import CASES


def verify(folder):
    doc=json.loads((folder/'report.json').read_text(encoding='utf-8'))
    assert doc['complete'] and set(doc['trials'])==set(CASES) and doc['steps']==40
    summary={}
    for key,(enemy,box,room) in CASES.items():
        trial=doc['trials'][key]
        assert (trial['enemy'],trial['box'],trial['room'])==(enemy,box,room)
        rows=trial['rows']
        assert len(rows)==40
        initial=math.degrees(math.atan2(enemy*doc['offset'],doc['distance']))
        assert abs(rows[0]['before']-initial)<.25
        for i in range(41):
            with Image.open(folder/key/f'{i:03}.png') as img:
                assert img.size==(320,240)
                img.verify()
        for i,r in enumerate(rows):
            assert abs(r['turn'])<=1
            assert abs(math.remainder(r['before']-r['dyaw']-r['after'],360))<1e-5
            if i:
                assert abs(r['before']-rows[i-1]['after'])<1e-5
        errors=[abs(r['after']) for r in rows]
        worst=max(errors[-5:] if enemy else errors)
        assert trial['passed']==(worst<=2)
        summary[key]=worst
    assert doc['passed']==(max(summary.values())<=2)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folders',type=Path,nargs='+')
    args=p.parse_args()
    for folder in args.folders:
        result=verify(folder)
        print(folder,sum(v<=2 for v in result.values()),{k:round(v,4) for k,v in result.items()})

