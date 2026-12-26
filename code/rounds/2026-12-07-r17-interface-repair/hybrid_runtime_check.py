"""Smoke test the opt-in runtime (including neutral compensation and masks)."""
import json
from pathlib import Path
import numpy as np
from hybrid_runtime import GradedT4T5Runtime,VISUAL_BASELINE,NamedRuntime,named
from named_runtime import ColourConnectome


def main():
    net=ColourConnectome();rt=GradedT4T5Runtime(net);n=len(net.directions);mask=np.ones(n,bool);mask[:12]=False
    rgb=np.full((n,3),VISUAL_BASELINE,np.float32);rgb[:12]=1;ca=rt.step(rgb,mask);sa=rt.state.copy();rt.reset();rgb[:12]=0;cb=rt.step(rgb,mask)
    np.testing.assert_array_equal(sa,rt.state);np.testing.assert_allclose(rt.action(cb),0,atol=1e-6)
    rt.reset();rgb.fill(.7);out=rt.step(rgb,mask,connected=False);np.testing.assert_allclose(rt.action(out),0,atol=1e-6)
    az=np.degrees(np.arctan2(net.directions[:,1],net.directions[:,0]));idx={m:named.resolve_mode(net,m) for m in named.MODE_SLOTS};directions={}
    for s in (1,-1):
        rt.reset();series={m:[] for m in idx}
        for t in range(-12,41):
            lum=VISUAL_BASELINE+.30*np.sin(2*np.pi*(az-s*30*.05*max(0,t))/30+.83);image=np.repeat(lum[:,None],3,axis=1).astype(np.float32)
            rt.step(image,np.ones(n,bool))
            if t>0:
                for m,v in idx.items():
                    raw=named.group_scores(rt.state,v);series[m].append(raw['right']-raw['left'])
        directions[str(s)]={m:float(np.mean(x)) for m,x in series.items()};print(s,directions[str(s)],flush=True)
    result=dict(training_steps=0,masked_input_invariant=True,neutral_action=rt.action(cb).tolist(),no_edges=rt.action(out).tolist(),
                raw_R_minus_L=directions,expected_signs={m:directions['1'][m]<0<directions['-1'][m] for m in idx},
                scope='one held-out phase, real runtime, no Doom engine')
    with (Path(__file__).resolve().parent/'r18_hybrid_runtime_check.json').open('x',encoding='utf-8') as f:json.dump(result,f,indent=2)
    print(result,flush=True)


if __name__=='__main__':main()
