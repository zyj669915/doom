"""Render only completed full-network evaluations."""
from pathlib import Path
import json,datetime
d=Path('runs/r52')
lines=['# 果蝇连接组的局部视觉定向训练','',str(datetime.datetime.now())[:19]+' 本机时间。只列已完成的全脑开发集回放。','',
'每种刺激在 32 张原始游戏背景上分别测试左、右、中和无刺激。训练与开发地图分开。保持视觉接口和动作读出不变，仅在 R37 上训练 1,130 条已有 DNa02 入边的正增益。冻结 R48 单独参照。','',
'方向、有效、反转分母 64，其余分母 32。四项全对要求同背景左右均有效且中心和空场都不误转。','']
names=['冻结 R37','监督','乱标签','继续监督','监督后奖励','乱配奖励','纯奖励','冻结 R48']
for kind,title in [('white','白圆'),('dark','黑圆'),('bar','黑竖条')]:
    f=d/kind/'metrics.json'
    if not f.exists():continue
    r=json.loads(f.read_text())
    lines+=['## '+title,'','|组别|方向|有效|反转|左有效|右有效|中心误转|空场误转|四项全对|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for tag,label in zip(['base','sup','shuffle','continue_sup','reward','unpaired','reward_only','r48'],names):
        if tag in r:lines+=['|'+label+'|'+'|'.join(str(r[tag][k]) for k in 'sign effective wrong left right center empty all4'.split())+'|']
    if 'sup' in r:
        a,b=r['base'],r['sup']
        lines+=['',f"监督训练前后，有效正确转向从 {a['effective']}/64 变为 {b['effective']}/64，四项全对从 {a['all4']}/32 变为 {b['all4']}/32。"]
    lines+=['']
lines+=['这是受控局部刺激的离线实验。开发背景存在相关性。训练期奖励组采用全局模拟奖励，未验证解剖多巴胺机制。尚不能推断实际转角、闭环追踪、真实怪物识别或敌我区分。']
f=d/'REPORT.md';tmp=f.with_suffix('.tmp');tmp.write_text('\n'.join(lines),encoding='utf-8');tmp.replace(f)
