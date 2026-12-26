"""Render RGB frames and post-hoc measurements only after a complete live audit."""
from pathlib import Path
import hashlib,sys,json
import numpy as np
from PIL import Image,ImageDraw
import cv2
from render_tracking import FONT,BG,MINT,WHITE,AMBER,MUTED,PANEL,BLUE

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def video(root):
    a=read(root/'audit.json')
    stats=a['stats']
    if not __debug__ or stats['passed']!=40 or stats['stopped']!=40:
        raise ValueError('Require all passes')
    assert sha(Path(a['model']))==a['hash']
    size=(1280,840)
    path=root/'R34-live.mp4'
    assert not path.exists()
    w=cv2.VideoWriter(str(path.resolve()),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),10,size)
    if not w.isOpened():w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,size)
    assert w.isOpened()
    count=0
    def add(im,ticks):
        nonlocal count
        frame=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        for _ in range(ticks): w.write(frame)
        count+=ticks
    def page():
        img=Image.new('RGB',size,BG)
        d=ImageDraw.Draw(img)
        def label(x,y,s,n=24,c=WHITE):d.text((x,y),s,font=FONT[n],fill=c,anchor='lt')
        return img,d,label
    im,d,t=page()
    t(72,70,'R34   /   ViZDoom 实机测试',30,MINT)
    t(72,155,'果蝇脑网能否自主对准并停稳？',48)
    t(72,290,'同一份脑网权重控制全部 40 场。每场从约 15° 偏角开始。',28)
    t(72,364,'24 步内进入 ±2°，末 8 步保持在 ±2° 内，最后 5 步镜头不动。',26)
    t(72,438,'只有友军或空房时，镜头全程偏离起点不能超过 2°。',26)
    t(72,562,'房间内只有一个静止角色或没有角色。标线、名称和角度均在事后添加。',24,MUTED)
    t(72,639,'镜头只允许转向，未开启行走或射击。画面为决策步回放，非实时速度。',24,MUTED)
    add(im,72)
    names=list(a['cases'])
    assert len(names)==40
    order=list(dict.fromkeys(n[:-1] for n in names))
    for j,kind in enumerate(order):
        data=[]
        for suffix in ('L','R'):
            name=kind+suffix
            p=root/name
            assert sha(p/'report.json')==a['reports'][name] and sha(p/'frames.npz')==a['movies'][name]
            doc=read(p/'report.json')
            assert doc['hash']==a['hash'] and doc['summary']['passed']
            data.append((doc['rows'],np.load(p/'frames.npz')['frames']))
        control=kind in ['blue','marine','empty']
        title={'blue':'蓝色友军','marine':'友方士兵','empty':'空房'}.get(kind,kind)
        for i in range(33):
            im,d,t=page()
            t(28,27,'果蝇脑网   /   真实游戏转向',30)
            t(538,29,title,26,MINT if not control else BLUE)
            t(1032,32,f'第 {j+1:02} / 20 组',22,MUTED)
            for col,(rows,frames) in enumerate(data):
                x=24+628*col;cx=x+300
                err=rows[i]['error']
                val=abs(err-rows[0]['error']) if control else abs(err)
                t(x,92,('对照组' if control else '敌人')+('  ·  左侧起步' if not col else '  ·  右侧起步'),22)
                t(x+300,92,('镜头偏移' if control else '目标偏角')+f'    {val:.2f}°',22,MINT if val<=2 else AMBER)
                im.paste(Image.fromarray(frames[i]).resize((600,450),Image.Resampling.NEAREST),(x,130))
                for y,s in [(130,1),(579,-1)]:
                    d.line((cx,y,cx,y+24*s),fill=MINT,width=3)
                    d.line((cx-9,y+2*s,cx+9,y+2*s),fill=MINT,width=3)
                d.rounded_rectangle((x,596,x+600,758),radius=14,fill=PANEL)
                t(x+15,612,'偏移量' if control else '绝对偏角',18,MUTED)
                y0=735
                d.rectangle((x+132,y0-12,x+575,y0),fill='#265954')
                points=[]
                for k in range(i+1):
                    e=rows[k]['error']
                    value=abs(e-rows[0]['error']) if control else abs(e)
                    points.append((x+132+443*k/32,y0-min(18,value)*6))
                if len(points)>1:d.line(points,width=3,fill=MINT)
                t(x+15,708,'±2° 内',18,MINT)
                if i==32:t(x+15,654,'已停稳',20,MINT)
            t(24,790,'竖线为画面中轴。曲线根据每步操作后的游戏实测角度绘制。',20,MUTED)
            t(1032,789,f'第 {i:02} / 32 步',20)
            add(im,9 if i==0 else 16 if i==32 else 1)
    im,d,t=page()
    t(70,110,'实机验收通过    40 / 40',42,MINT)
    t(70,253,'17 种敌人各测左右两侧，另有 6 场友军与空房对照。',30)
    t(70,346,f"末 8 步最大偏角  {stats['peak_last8']:.2f}°     对照最大偏移  {stats['peak_drift']:.2f}°",26)
    t(70,455,'仅验证固定训练房中的静止角色。训练使用过这些场景，未验证移动追踪。',24,MUTED)
    t(70,507,f"敌人最终平均偏角  {stats['mean_final']:.2f}°     全部 40 场最后 5 步镜头停稳。",24,MUTED)
    t(70,609,'权重校验    '+a['hash'][:20],20,MINT)
    add(im,55)
    w.release()
    v=cv2.VideoCapture(str(path))
    for j in range(count):
        ok,f=v.read()
        assert ok and f.shape==(840,1280,3)
        if j==94:cv2.imwrite(str(root/'preview.png'),cv2.resize(f,(896,588)))
    assert not v.read()[0]
    v.release()
    print('decoded',count)
if __name__=='__main__':video(Path(sys.argv[1]))
