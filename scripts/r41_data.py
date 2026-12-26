"""Build an endpoint-matched development panel. No game control."""
from r40_seq import *
from r37_data import eye_directions, DEFAULT_ROOT
from collections import Counter
import random

def panel(out,still=False,sweep=False):
    out=Path(out); out.mkdir(exist_ok=False,parents=True)
    roots=['r41/still','r41/hold'] if still else ['r37','r38/train','r40/train','r40/dev']
    if sweep:
        assert still and Path('data/r41/sweep/collect.json').exists()
        roots.append('r41/sweep')
    files={}; pools={'train':[],'dev':[]}
    for root in roots:
        for p in sorted((Path('data')/root).glob('m??-r*.json')):
            rows=episode_rows(p)
            if not rows:continue
            m=rows[0]['map']
            assert m<=28 and all(r['map']==m for r in rows)
            split='dev' if m in DEV_MAPS else 'train'
            ep=root.replace('/','_')+'_'+p.stem
            files[ep]=(p,rows)
            for w in windows(dict(name=ep,rows=rows,map=m,route=rows[0]['route'])):
                win=rows[w['start']:w['start']+8]
                if still:
                    if any(z['keys'] for z in win) or (w['route']!=4 and win[0]['t']<90):continue
                    if np.ptp([z['camera'] for z in win],axis=0).max()>1e-4:continue
                if w['cls'] in ('left','right') and not w['tier']:continue
                if w['cls']=='center':assert abs(w['bearing'])<=2
                pools[split].append(w)
    doc=dict(protocol='r41-endpoint',episodes=[],still=still,radius=4,counts={})
    used=set(); selected={}
    for split,lst in pools.items():
        rng=random.Random(4107);rng.shuffle(lst)
        seen=set(); pick=[]; counts=Counter()
        for w in sorted(lst,key=lambda w:w['cls']=='empty'):
            key=w['ep'],w['cls']
            if key in seen or w['hash'] in used:continue
            if counts[w['cls']]>= (60 if still else 16):continue
            seen.add(key);used.add(w['hash']);pick.append(w);counts[w['cls']]+=1
        print(split,counts,flush=True)
        doc['counts'][split]=dict(counts)
        selected[split]=pick
    M,mask=sensor(eye_directions(DEFAULT_ROOT,1771),4)
    (out/'f').mkdir()
    hashes={}
    for split,lst in selected.items():
        hashes[split]=set()
        for ep in sorted(set(w['ep'] for w in lst)):
            p,rows=files[ep]
            frames=np.load(p.with_suffix('.npz'))['frames']
            assert len(frames)==len(rows)
            rgb=np.zeros((len(rows),1771,3),np.float32)
            for w in lst:
                if w['ep']!=ep:continue
                w['stem']=len(doc['episodes'])
                for i in range(w['start'],w['start']+8):
                    f=frames[i];h=hashlib.sha256(f).hexdigest()
                    assert h==rows[i]['hash']
                    hashes[split].add(h); rgb[i]=retina(M,mask,f)
            np.savez_compressed(out/'f'/(ep+'.npz'),rgb=rgb,mask=mask)
            doc['episodes'].append(dict(name=ep,path=str(p),split=split))
        np.savez(out/(split+'.npz'),**{k:np.array([w[k] for w in lst]) for k in ('stem','start','t0','cls','action','bearing','short','map','route','tier')})
    assert not hashes['train']&hashes['dev']
    doc['samples']=selected
    (out/'seq.json').write_text(json.dumps(doc,indent=1))
if __name__=='__main__':panel(sys.argv[1], '--still' in sys.argv,'--sweep' in sys.argv)
