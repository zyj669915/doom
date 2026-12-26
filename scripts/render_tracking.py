"""Render source RGB frames with post-hoc overlays after the entire R30 suite passes."""
from pathlib import Path
import argparse,hashlib,json
import cv2
import numpy as np
from PIL import Image,ImageDraw,ImageFont

BG='#0b1420'
PANEL='#132232'
WHITE='#edf2f5'
MUTED='#abbfd1'
MINT='#61e5be'
AMBER='#ffc877'
BLUE='#78bdff'
FONT={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in (18,19,20,22,24,26,28,30,32,35,38,42,48,54)}
LUT={'search':'自主扫视','confirm':'确认候选','track':'跟踪目标','lost':'暂时丢失','idle':'扫视完成','end':'验收通过'}
NAMES={'mixed':'双敌人与蓝色友军','mixed2':'双敌人与友方士兵','control':'金属墙 · 仅友方士兵',
       'scanLeft':'视野外搜索 · 左侧','scanRight':'视野外搜索 · 右侧','two':'双敌人 · 保持同一目标',
       'blue':'仅蓝色友军','marine':'仅友方士兵','empty':'无目标房间'}
SIZE=(1440,900)


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canvas():
    im=Image.new('RGB',SIZE,BG)
    pen=ImageDraw.Draw(im)
    def label(x,y,text,size=22,c=WHITE):
        pen.text((x,y),str(text),font=FONT[size],fill=c,anchor='lt')
    return im,pen,label


def panel(key,doc,frames,i,num,total):
    im,d,t=canvas()
    case,rows,summary=doc['case'],doc['rows'],doc['summary']
    end=i==len(rows)
    target=summary['target']
    state=rows[-1]['after'] if end else rows[i]['before']
    mode='end' if end else rows[i]['decision']['mode']
    pick=None if end else rows[i]['decision']['pick']
    t(36,23,'果蝇视觉   /   移动目标跟踪',35)
    t(657,30,'ViZDoom   ·   实机逐步回放',22,MUTED)
    t(1054,28,f'R30      /      第 {num:02} 场，共 {total} 场',22,MINT)
    im.paste(Image.fromarray(frames[i]).resize((960,720),Image.Resampling.NEAREST),(36,90))
    d.rounded_rectangle((1024,90,1404,810),radius=18,fill=PANEL)
    # Only post-processing. The model sees the original 320 x 240 frame.
    for y,s in ((90,1),(809,-1)):
        d.line((515,y,515,y+22*s),fill=WHITE,width=3)
        d.line((503,y+2*s,527,y+2*s),fill=WHITE,width=3)
    if pick:
        px=int(36+3*(pick['x']+.5))
        d.polygon([(px-10,327),(px+10,327),(px,341)],fill=MINT)
        d.polygon([(px-10,564),(px+10,564),(px,550)],fill=MINT)
    t(1050,122,NAMES.get(key,key),28)
    ally=case.get('ally','blue')
    t(1050,175,{'blue':'蓝色友军在场','marine':'友方士兵在场',None:'无友军'}[ally],20,BLUE)
    t(1050,240,LUT[mode],35,MINT if mode in ('track','end') else AMBER)
    t(1050,305,'当前水平误差' if target else '累计错误锁定',20,MUTED)
    if target:
        val=state['actors'][target]['error']
        t(1050,347,f'{abs(val):.2f}°',48,MINT if abs(val)<=3 else WHITE)
        t(1050,426,'敌人在左' if val>2 else '敌人在右' if val<-2 else '已进入 ±2°',22)
        trace=[r['before']['actors'][target]['error'] for r in rows]+[rows[-1]['after']['actors'][target]['error']]
        # Expand the center of the trace to show fine corrections.
        def py(x):
            return int(559-72*np.arcsinh(x/2)/np.arcsinh(10))
        d.rectangle((1050,py(3),1376,py(-3)),fill='#154041')
        d.line((1050,559,1376,559),fill='#76a9a0')
        pts=[(1050+326*j/len(rows),py(np.clip(v,-20,20))) for j,v in enumerate(trace[:i+1])]
        if i:
            d.line(pts,fill=MINT,width=3)
        x,y=pts[-1]
        d.ellipse((x-4,y-4,x+4,y+4),fill=WHITE)
        t(1050,649,'绿色带 ±3°  ·  纵轴放大中心区',19,MUTED)
    else:
        t(1050,347,'0 次',48,MINT)
        t(1050,455,'未跟随任何角色',22)
        t(1050,511,'搜索路线预先固定',20,MUTED)
        t(1050,551,'扫视经过友军不算锁定',20,MUTED)
    t(1050,706,f'第 {i:02} / {len(rows)} 步',22)
    d.rounded_rectangle((1050,759,1376,766),radius=3,fill='#354857')
    if i:
        d.rounded_rectangle((1050,759,1050+326*i/len(rows),766),radius=3,fill=MINT)
    t(36,848,'白线为画面中轴，绿色三角为模型锁定方向。标注和误差在运行结束后添加。',20,MUTED)
    t(1060,847,'仅转向    /    未开火',22)
    return im


def render(folder,path):
    if not __debug__ or path.exists():
        raise ValueError('Use assertions and a new output path')
    audit=read(folder/'verified.json')
    stats=audit['stats']
    assert stats['trials']==26 and all(c['passed'] for c in audit['cases'].values())
    assert stats['friend_locks']==stats['false_locks']==0
    order=['mixed','scanRight','DoomImp','Spectre','two','blue','mixed2','scanLeft','marine']
    order+=[key for key in audit['cases'] if key not in order and key!='empty']+['empty']
    w=cv2.VideoWriter(str(path.resolve()),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),10,SIZE)
    if not w.isOpened():
        w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,SIZE)
    assert w.isOpened()
    count=0
    def show(im,n):
        nonlocal count
        img=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        for _ in range(n):
            w.write(img)
        count+=n
    im,d,t=canvas()
    t(80,98,'R30   /   ViZDoom',30,MINT)
    t(80,210,'从视觉识别到移动目标跟踪',54)
    t(80,343,'17 种敌人   ·   视野外搜索   ·   双敌人   ·   友军与空房对照',32)
    t(80,480,'镜头由控制器逐步转动。角色按预设路线横移、折返，保持正面姿势。',26,MUTED)
    t(80,548,'友军使用可见的蓝色队服或士兵外观。外观完全相同时无法仅凭图像分辨。',26,MUTED)
    t(80,733,'每秒回放 10 个决策步，首尾停留便于观察。回放速度不代表实时推理速度。',22,MUTED)
    show(im,45)
    for num,key in enumerate(order,1):
        p=folder/key
        assert digest(p/'report.json')==audit['reports'][key]
        assert digest(p/'frames.npz')==read(p/'frames.sha256.json')['sha256']
        doc=read(p/'report.json')
        frames=np.load(p/'frames.npz')['frames']
        for i in range(len(frames)):
            show(panel(key,doc,frames,i,num,len(order)),8 if i==0 else 11 if i==len(frames)-1 else 1)
    im,d,t=canvas()
    t(80,90,'验收汇总    /    26 场全部通过',42,MINT)
    t(80,217,f"进入 ±2° 后，{stats['within3']} / {stats['tracked_steps']} 步保持在 ±3°",35)
    t(80,319,f"跟踪平均绝对误差 {stats['mean']:.2f}°     ·     末五步最大偏差 {stats['max_final5']:.2f}°",30)
    t(80,427,'误锁友军 0 次     ·     双敌人跟踪未切换目标',30)
    t(80,591,'测试限制',24,AMBER)
    t(80,661,'固定观察位置、三种墙面、可见敌友外观。未测试同外观阵营、自由战斗或射击。',24,MUTED)
    show(im,55)
    w.release()
    cap=cv2.VideoCapture(str(path))
    got=0
    while True:
        ok,fr=cap.read()
        if not ok:
            break
        assert fr.shape==(900,1440,3)
        got+=1
    cap.release()
    assert got==count
    print(got,'frames decoded')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    render(args.folder,args.output)
