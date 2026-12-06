"""Frozen mirrored direction and RGB-vs-achromatic checks (no training)."""
import argparse,json
from pathlib import Path
import numpy as np
from arena import Arena,Layout,wrap
from experiment import SyntheticArena,observation,batch_observations
from colour_controller import ColourConnectome,chromatic_probe


def run(directory,output,engine):
    source=json.loads((directory/'report.json').read_text(encoding='utf-8'));p=source['settings']
    net=ColourConnectome(p['root'],readout=p['readout'],baseline=96/255,colour=not p['grayscale'])
    with np.load(directory/'readout.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['body_ids'],net.body_ids[net.outputs]);w=z['weight']
    color=chromatic_probe(net);net.colour=False;gray=chromatic_probe(net);net.colour=not p['grayscale']
    layouts=[Layout(f'mirror_{i}',72282+i,0,0,-bearing) for i,bearing in enumerate([-40,-30,-20,-12,12,20,30,40])]
    cls=Arena if engine=='doom' else SyntheticArena
    arenas=[cls(l,output.parent/'turn_maps') for l in layouts];state=net.state(len(arenas))
    rows=[dict(target_bearing_deg=-l.start_yaw,first_turn_deg=None) for l in layouts]
    try:
        for _ in range(5):
            rgb,mask=batch_observations([observation(a,net,engine) for a in arenas],net);state=net.step_rgb(rgb,state,p['steps'],visible=mask);actions=np.clip(state[net.outputs].T@w,[-1,0],[1,1])
            for a,u,r in zip(arenas,actions,rows,strict=True):
                before=a.pose();a.act(u);d=float(wrap(a.pose()[2]-before[2]))
                if r['first_turn_deg'] is None and abs(d)>.5:r['first_turn_deg']=d
    finally:
        for a in arenas:a.close()
    for r in rows:r['correct']=r['first_turn_deg'] is not None and bool(np.sign(r['first_turn_deg'])==np.sign(r['target_bearing_deg']))
    result=dict(engine=engine,direction_correct=sum(r['correct'] for r in rows),total=len(rows),rows=rows,colour_probe=color,grayscale_probe=gray)
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('directory',type=Path);p.add_argument('output',type=Path);p.add_argument('--engine',choices=('doom','synthetic'),default='synthetic');a=p.parse_args();run(a.directory,a.output,a.engine)
