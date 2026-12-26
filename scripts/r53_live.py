"""One game per trial. Azimuth is renderer/scoring only, never passed to brain."""
from r53_fit import *
from contextlib import ExitStack
def forward(m,frames):
    a,b,mask=encode(m,frames)
    y=replay(m,(a,b,mask)).sum(0)
    assert np.isfinite(y).all()
    return y,np.where(abs(y)>=.8,-2*np.sign(y),0)
def yaw(g):return g.get_game_variable(v.GameVariable.ANGLE)
def main(tag,exam=False):
    d=R/(('exam_' if exam else 'live_')+tag);d.mkdir(exist_ok=True)
    if (d/'result.json').exists():raise FileExistsError(d)
    p=R/(tag+'.npz') if tag!='r52' else D/'white/sup.npz'
    m=Fast(BASE,EDGE);setbrain(m,p)
    trials=[(k,q) for k in dev for q in (12,-12,19,-19,0)]+[(4,None),(11,None)]
    if exam:
        proof=json.loads((R/('live_'+tag)/'result.json').read_text())
        s=stats(np.load(R/(tag+'_dev.npy')))
        assert s['sign']>=61 and s['effective']>=58 and s['wrong']<=3 and max(s['empty'],s['center'])<=1
        assert proof['side']>=22 and proof['center']==6 and proof['empty_no_motion']==2
        trials=[(k,q) for k in (29,30,31,32) for q in (9,-9,14,-14,21,-21,0,None)]
    with ExitStack() as stack:
        games=[]
        for i,(k,q) in enumerate(trials):
            g=game('live'+str(i));stack.callback(g.close)
            start(g,k);g.make_action([0],10)
            assert abs(g.get_game_variable(v.GameVariable.CAMERA_FOV)-90)<.1
            games.append(g)
        ref=np.array([yaw(g) for g in games])
        target=ref+np.array([q or 0 for k,q in trials])
        trace=[]
        for step in range(19):
            angles=np.array([yaw(g) for g in games])
            err=(target-angles+180)%360-180
            raw=np.stack([g.get_state().screen_buffer for g in games])
            frames=np.stack([dot(im,160*np.tan(np.radians(e)) if q is not None and abs(e)<45 else None) for im,e,(_,q) in zip(raw,err,trials)])
            trace.append(err)
            if step==18:
                np.savez(d/'last.npz',raw=raw,frames=frames,err=err)
                break
            y,act=forward(m,frames)
            np.savez(d/f's{step}.npz',raw=raw,frames=frames,err=err,y=y,act=act,angles=angles)
            for g,a in zip(games,act):g.make_action([float(a)])
            print(step,round(abs(err[:30]).mean(),2),int(sum(abs(err[:30])<=2)),time.strftime('%H:%M:%S'),flush=True)
    trace=np.stack(trace)
    ok=(abs(trace[-5:])<=2).all(0)&(np.ptp(trace[-5:],axis=0)<.05)
    side=[i for i,(_,q) in enumerate(trials) if q]
    center=[i for i,(_,q) in enumerate(trials) if q==0]
    empty=[i for i,(_,q) in enumerate(trials) if q is None]
    result=dict(trials=trials,side=int(ok[side].sum()),center=int(ok[center].sum()),empty_no_motion=int((abs(trace[:,empty])<.05).all(0).sum()),trace=trace.tolist())
    (d/'result.json').write_text(json.dumps(result,indent=2))
    print(result['side'],result['center'],result['empty_no_motion'])
if __name__=='__main__':main(sys.argv[1],'--exam' in sys.argv)
