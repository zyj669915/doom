from r48_inventory import F,json
import numpy as np
out={**json.loads((F/'done.json').read_text()),**json.loads((F/'follow_done.json').read_text())}
act=lambda y:np.where(abs(y)>=.8,np.sign(y),0)
names=['frozen','legacy','sup','shuffle','quota','uniform','continue','dan','scalar','unpaired','dan4811','scalar4811','unpaired4811','dan4823','scalar4823','unpaired4823']
cn=['冻结','旧 256 重训','监督','左右乱序重筛','新旧各半','样本等权','继续监督','模拟多巴胺 4803','直接奖励 4803','打乱奖励 4803','模拟多巴胺 4811','直接奖励 4811','打乱奖励 4811','模拟多巴胺 4823','直接奖励 4823','打乱奖励 4823']
lines=['## 开发集明细','', '|组别|方向 /96|左有效 /48|右有效 /48|有效 /96|反向 /96|空误 /32|中误 /32|双对 /48|总对 /160|','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k,name in zip(names,cn):
    r=out[k]
    v=[r[x]['hit'] for x in ['direction','left_eff','right_eff','effective']]+[r['wrong'],r['empty_turn']['hit'],r['center_turn']['hit'],r['both'],r['correct']]
    lines.append('|'+name+'|'+'|'.join(map(str,v))+'|')
for s in ['','4811','4823']:
    a,b=[np.load(F/(k+s+'.npy')) for k in ['dan','scalar']]
    print(s,'discrete differences',sum(act(a)!=act(b)),abs(a-b).max())
print(*lines,sep='\n')
(F/'table.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
