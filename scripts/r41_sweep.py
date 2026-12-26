"""Open-loop turning separated by hands-off intervals. No perception in key generation."""
import r40_collect as c
import json
import numpy as np
from pathlib import Path
from collections import Counter
from r40_seq import windows,episode_rows,DEV_MAPS

def keys(t,r):
    # Every action boundary is a multiple of 6; saved key lists cover every tic.
    tick=t//6
    ident=r-20
    move=(0,5,9,13)[ident//4]
    if tick<move:
        return ['MOVE_FORWARD']+(['USE'] if tick%5==0 else [])
    if tick==move:return ['ATTACK']
    phase=(tick-move-1)%12
    if phase<(1+ident%2):
        return ['TURN_LEFT' if (ident//2)%2 else 'TURN_RIGHT']
    return []

def main():
    c.keys=keys
    out=Path('data/r41/sweep');out.mkdir(exist_ok=True)
    g=c.open_game('runs/r41/sweep.ini',4110)
    counts=Counter()
    try:
        for r in [20,22,25,27,29,31,32,34,21,23,24,26,28,30,33,35]:
            for m in [4,11,17,18,19,20,1,2,9,10,14,15,23,26]:
                if (out/'PAUSE').exists():return
                path=out/f'm{m:02d}-r{r}-s4110'
                jp=path.with_suffix('.json')
                if not jp.exists():
                    f,b,rows=c.capture(g,m,r,480,6)
                    if not rows:continue
                    np.savez_compressed(path.with_suffix('.npz'),frames=f,masks=b)
                    jp.write_text(json.dumps(rows))
                rows=episode_rows(jp)
                have=set()
                for w in windows(dict(name=path.stem,map=m,route=r,rows=rows)):
                    win=rows[w['start']:w['start']+8]
                    if any(z['keys'] for z in win) or w['t0']<90:continue
                    if np.ptp([z['camera'] for z in win],axis=0).max()>1e-4:continue
                    if w['cls'] in ('left','right') and not w['tier']:continue
                    have.add(w['cls'])
                for k in have:counts[('dev' if m in DEV_MAPS else 'train')+'_'+k]+=1
                stats=dict(episode=path.stem,raw_episode_counts=dict(counts))
                print(stats,flush=True)
                (out/'progress.json').write_text(json.dumps(stats,indent=1))
    finally:g.close()
    (out/'collect.json').write_text(json.dumps(dict(wad=c.sha(c.PKG/'freedoom2.wad'),seed=4110)))
if __name__=='__main__':main()
