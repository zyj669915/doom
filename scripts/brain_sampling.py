"""Offline measurement only. Never return engine labels to the network."""
from pathlib import Path
from unittest.mock import patch
import numpy as np
from static_enemy import ColourConnectome,project,save_json
from tracking_world import world,arena
from tracking_cases import suite,act

def audit(out):
    out.mkdir(parents=True,exist_ok=False)
    net=ColourConnectome()
    engine=arena.vzd.DoomGame
    def labeled():
        g=engine()
        g.set_labels_buffer_enabled(True)
        return g
    info={}
    with patch.object(arena.vzd,'DoomGame',labeled):
        for name,case in list(suite().items())[:17]:
            opts=case.copy()
            opts.pop('steps')
            with world(out/name,**opts) as g:
                seen=[]
                for i in range(36):
                    state=g.game.get_state()
                    values=[o.value for o in state.labels if o.object_name=='R30Mover']
                    mask=np.isin(state.labels_buffer,values).astype(np.float32)
                    rgb,vis=project(net,np.repeat(mask[:,:,None]*255,3,axis=2),120)
                    seen.append(dict(pixels=int(mask.sum()),columns=int(np.sum(vis & (rgb[:,0]>.5))),
                                     touched=int(np.sum(vis & (rgb[:,0]>0)))))
                    act(g,0.)
            info[name]=seen
            print(name,min(x['columns'] for x in seen),max(x['columns'] for x in seen),seen[0],flush=True)
    save_json(out/'sampling.json',info)

if __name__=='__main__':
    audit(Path('runs/r31-rays'))

