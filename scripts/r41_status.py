"""Aggregate only completed epochs. No checkpoint selection on test data."""
import json,sys,statistics
from pathlib import Path
R=Path('runs/r41')
def read(p):return json.loads(p.read_text(encoding='utf8'))
def scores(d):
    vals=[]
    for key in ('direction','effective','empty_turn','center_turn'):
        v=d[key]
        vals.append(round(100*v['hit']/v['n'],2) if v and v['n'] else None)
    return vals
def show():
    panel=read(R/'panel/seq.json')
    data=dict(panel=panel['counts'],passed=False,scope='S1a development only; insufficient independent samples')
    print('direction %, effective %, empty false %, center false %')
    for p in sorted(R.glob('*/result.json')):
        doc=read(p)
        if 'scores' not in doc:continue
        data[p.parent.name]={k:scores(v) for k,v in doc['scores'].items()}
        print(p.parent.name,data[p.parent.name])
    for p in sorted(R.glob('campaign-*/config.json')):
        root=p.parent
        cfg=read(p)
        summary={}
        for arm in cfg['arms']:
            vals=[]
            for seed in cfg['seeds']:
                folder=root/f'{seed}-{arm}'
                entries=sorted(folder.glob('score*.json'))
                if entries:
                    summary[folder.name]={q.stem:scores(read(q)) for q in entries}
                    print(root.name,folder.name,entries[-1].stem,scores(read(entries[-1])))
                if (folder/'done.json').exists():
                    vals.append(scores(read(folder/f"score{cfg['epochs']}.json")))
            if len(vals)==len(cfg['seeds']):
                summary[arm+'_mean']=[round(statistics.mean(v),2) for v in zip(*vals)]
                print('mean',arm,summary[arm+'_mean'])
        if (root/'progress.json').exists():summary['progress']=read(root/'progress.json')
        summary['complete']=(root/'done.json').exists()
        data[root.name]=summary
    if (R/'campaign.err').exists() and (R/'campaign.err').stat().st_size:print((R/'campaign.err').read_text()[-500:])
    (R/'summary.json').write_text(json.dumps(data,indent=1))
if __name__=='__main__':show()
