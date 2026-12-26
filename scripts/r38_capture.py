"""Unmodified single player. Predefined button playlists never inspect targets or location."""
from r37_collect import open_game,sha,pkg,v
from pathlib import Path
import r37_collect as source
import json,sys,numpy as np
TRAIN=[1,2,6,8,9,10,12,14,15,21,22,23,24,25,26,27,28]
TEST=[29,30,31,32]
def actions(t,r):
    # Alternate panning while walking. No observation enters this function.
    out=[]
    if t%31<3:out.append('USE')
    if r in [4,5,6,7]:
        if t<68 or (t//60)%3==0:out.append('MOVE_FORWARD')
        if r>=6 and t%64<4:out.append('ATTACK')
        if t>=35:
            k=(t-35)%64
            left=(r%2==0)==(k<14 or k>=46)
            if k<14 or 18<=k<42 or k>=46:out.append('TURN_LEFT' if left else 'TURN_RIGHT')
    else:
        if t%80<50:out.append('MOVE_FORWARD')
        if t%80>=50:out.append('MOVE_LEFT' if r%2==0 else 'MOVE_RIGHT')
        if t%75<5:out.append('ATTACK')
        if t%120>=103:out.append('TURN_LEFT' if r%2==0 else 'TURN_RIGHT')
    return out
def collect(split):
    root=Path('data/r38')/split;root.mkdir(exist_ok=True,parents=True)
    maps=TRAIN if split=='train' else TEST
    routes=[4,5,6,7] if split=='train' else list(range(10))
    if split=='test':assert Path('runs/r38/frozen.json').is_file()
    old=source.keys
    try:
        for route in routes:
            g=open_game(root,True)
            try:
                g.set_seed(3800+route)
                source.keys=old if route<4 else actions
                for m in maps:
                    p=root/f'm{m:02d}-r{route}'
                    if p.with_suffix('.json').exists():continue
                    f,mask,rows=source.capture(g,m,route,360,True)
                    assert rows and all(r['fov']==90. for r in rows)
                    np.savez_compressed(p.with_suffix('.npz'),frames=f,masks=mask)
                    p.with_suffix('.json').write_text(json.dumps(rows))
                    print(split,m,route,len(rows),flush=True)
            finally:g.close()
    finally:source.keys=old
    (root/'manifest.json').write_text(json.dumps(dict(maps=maps,routes=routes,version=v.__version__,
        cfg=sha(pkg/'scenarios/freedoom2.cfg'),wad=sha(pkg/'freedoom2.wad')),indent=1))
if __name__=='__main__':
    assert sys.argv[1] in ('train','test')
    collect(sys.argv[1])
