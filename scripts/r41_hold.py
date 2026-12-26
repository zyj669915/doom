"""Predefined walk to encounter, then stop all keys. No label or camera feedback."""
import r40_collect as c
from pathlib import Path
import numpy as np
import json
def keys(t,r):
    # Each record lasts 210 tics. The final 120 have no input.
    if t>=90:return []
    a=[]
    if t<68:a.append('MOVE_FORWARD')
    if t<4 or 35<=t<39:a.append('USE')
    if t<5:a.append('ATTACK')
    if 68<=t<68+(r-8)%3*6:a.append('TURN_LEFT' if r<11 else 'TURN_RIGHT')
    return a
def main():
    out=Path('data/r41/hold');out.mkdir(exist_ok=True)
    c.keys=keys
    g=c.open_game('runs/r41/native.ini',4102)
    try:
        for r in (8,9,12,10,13):
            for m in (1,2,4,6,9,10,11,12,14,15,18,19,23,25,26,27):
                tag=out/f'm{m:02d}-r{r}-s4102'
                if tag.with_suffix('.json').exists():continue
                f,b,rows=c.capture(g,m,r,210,6)
                assert rows and all(not z['keys'] for z in rows if z['t']>=90)
                np.savez_compressed(tag.with_suffix('.npz'),frames=f,masks=b)
                tag.with_suffix('.json').write_text(json.dumps(rows))
                print(r,m,len(rows),flush=True)
    finally:g.close()
    (out/'collect.json').write_text(json.dumps(dict(wad=c.sha(c.PKG/'freedoom2.wad'),seed=4102)))
if __name__=='__main__':main()
