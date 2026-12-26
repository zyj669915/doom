from r42_bridge import *
def main():
    d=dict(np.load(P/'dev.npz'))
    out={}
    for s in seeds:
        f=R/f'seed{s}'
        assert (f/'summary.json').exists() and (f/'contrast.json').exists()
        out[s]={}
        for tag in ['frozen','all495','permuted','subset61','other434','contrast']:
            y,b,c=[np.load(f/(k+'_'+tag+'.npy')).astype(float) for k in arms]
            y0=np.load(f/'E_frozen.npy')
            row=dict(score=metrics(y,d),off=contrast(y,b,d),shuffled=contrast(y,c,d),trained=contrast(y,y0,d))
            for x,key in [(b,'off'),(c,'shuffled')]:
                diff=y-x
                row[key]['class_mean']={lab:float(diff[d['cls']==lab].mean()) for lab in np.unique(d['cls'])}
                row[key]['positive']=int(sum(diff>0))
                row[key]['centered_rms']=float(diff.std())
            out[s][tag]=row
    info={}
    def r(z):return float(np.sqrt(np.mean(np.array(z)**2)))
    for tag in out[11]:
        rows=[out[s][tag] for s in seeds]
        info[tag]={k:[q['score'][k]['hit'] for q in rows] for k in ('direction','effective','empty_turn','center_turn')}
        for key in ['off','shuffled','trained']:
            info[tag][key]=dict(changed=sum(q[key]['changed'] for q in rows),
              rms=r([q[key]['rms'] for q in rows]),max=max(q[key]['max_signal'] for q in rows))
        info[tag]['positive']=[q['off']['positive'] for q in rows]
        info[tag]['offmeans']={lab:float(np.mean([q['off']['class_mean'][lab] for q in rows])) for lab in np.unique(d['cls'])}
        print(tag,info[tag])
    save(R/'results.json',dict(per_seed=out,summary=info,development_only=True,passed=False))
if __name__=='__main__':main()
