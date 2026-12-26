from pathlib import Path
import numpy as np,json
R=Path('runs/r53')
lines=['# R53 白圆定向与停止','',
'固定复眼和解码，训练 1,130 条 DNa02 已有入边的正增益。未改变背景或增加外部识别器，在原始画面局部叠加白色圆形刺激。各行使用单份检查点。','',
'## 新位置静态开发测试','',
'|权重|方向 /64|有效 /64|反向 /64|中心误转 /32|空场误转 /32|四项全对 /32|','|---|---:|---:|---:|---:|---:|---:|']
for k in ['r52','sup','equal','shuffle','near','no_near','random','balance','control','robust','margin','medium','focus','steady']:
    f=R/(k+'_dev.npy')
    if not f.exists():continue
    a=np.load(f).reshape(32,4);v=a[:,:2]*[1,-1]
    stats=[(v>0).sum(),(v>=.8).sum(),(v<=-.8).sum(),(abs(a[:,2])>=.8).sum(),(abs(a[:,3])>=.8).sum(),((v>=.8).all(1)&(abs(a[:,2:])<.8).all(1)).sum()]
    lines+=['|'+k+'|'+'|'.join(map(str,stats))+'|']
lines+=['','## 实机结果','',
'|实验|侧方停稳|中心停稳|无点不动|侧方末步平均绝对误差|','|---|---:|---:|---:|---:|']
for f in sorted(R.glob('*/result.json')):
    r=json.loads(f.read_text());t=r['trials'];e=np.array(r['trace'])
    ids=[i for i,(_,q) in enumerate(t) if q];c=sum(q==0 for _,q in t);n=sum(q is None for _,q in t)
    lines+=[f"|{f.parent.name}|{r['side']}/{len(ids)}|{r['center']}/{c}|{r['empty_no_motion']}/{n}|{abs(e[-1,ids]).mean():.3f}°|"]
lines+=['','[刺激、地图与验收协议](PROTOCOL.md)。同一组开发背景多次使用，不能作为独立盲测。每步从初态处理当前帧，时间为同步游戏步数。视频如有仅展示通过后的完整实验回放。']
(R/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

