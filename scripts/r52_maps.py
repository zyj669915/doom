"""Paired per-map metrics for the prespecified supervised branch."""
from r52_fit import stats, D, np, json,sys
k=sys.argv[1]; d=D/k
rows=json.loads((d/'rows.json').read_text())[32:]
maps=np.array([r['m'] for r in rows])
lines=['# '+k+' 开发地图分层','', '每列均按冻结 R37 → 监督训练表示。有效的分母为背景数两倍，其余为背景数。','',
'|地图|背景数|有效|居中误转|空场误转|四项全对|','|---|---:|---:|---:|---:|---:|']
a,b=[np.load(d/(n+'_dev.npy')).reshape(-1,4) for n in ['base','sup']]
for m in sorted(set(maps)):
    mask=maps==m
    x,y=stats(a[mask]),stats(b[mask])
    lines+=[f'|{m:02}|{sum(mask)}|'+'|'.join(f'{x[i]} → {y[i]}' for i in ['effective','center','empty','all4'])+'|']
lines+=['','地图内多个画面可能来自同一局，不能当成独立重复。']
(d/'maps.md').write_text('\n'.join(lines),encoding='utf-8')
