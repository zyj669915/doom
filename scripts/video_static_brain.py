"""Video of frozen ViZDoom stimuli and brain outputs, after the raw-RGB audit."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import cv2
from PIL import Image,ImageDraw,ImageFont
from render_tracking import FONT,BG,PANEL,WHITE,MUTED,MINT,AMBER,BLUE

def render(root):
    doc=json.loads((root/'exam.json').read_text(encoding='utf8'))
    rows=doc['rows']
    if not __debug__ or not doc['passed'] or len(rows)!=82 or not all(r['passed'] for r in rows):
        raise RuntimeError('Requires full pass')
    assert hashlib.sha256(Path(doc['model']).read_bytes()).hexdigest()==doc['hash']
    imgs=np.load(root/'sources.npz')['frames']
    for r,f in zip(rows,imgs,strict=True):
        assert r['digest']==hashlib.sha256(f.tobytes()).hexdigest()
    path=root/'R33-static.mp4'
    assert not path.exists()
    size=(1280,840)
    w=cv2.VideoWriter(str(path.resolve()),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),10,size)
    if not w.isOpened(): w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,size)
    assert w.isOpened()
    count=0
    def show(im,n):
        nonlocal count
        bgr=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        for i in range(n): w.write(bgr)
        count+=n
    def screen():
        im=Image.new('RGB',size,BG)
        d=ImageDraw.Draw(im)
        def text(x,y,s,n=24,c=WHITE):
            d.text((x,y),s,font=FONT[n],fill=c,anchor='lt')
        return im,d,text
    im,d,t=screen()
    t(65,74,'R33    /    静态视觉行为测试',32,MINT)
    t(65,178,'果蝇能否对敌人产生定向反应？',48)
    t(65,311,'ViZDoom 原始静帧   →   固定复眼投影   →   脑网   →   左右 DNa02 活动差',26)
    t(65,409,'每张图单独重置脑网，连续输入 7 次。横条显示累计转向请求，镜头保持固定。',24,MUTED)
    t(65,474,'敌人侧要求至少 2°，友军和空房要求不超过 ±2°。',24,MUTED)
    t(65,578,'画面中的名称来自考题。只测转向行为，未要求脑网说出物种名称。',24,AMBER)
    t(65,716,'82 张画面    /    17 种怪物    /    两种友军    /    空房对照',24,MINT)
    show(im,65)
    groups=[(j,j+1) for j in range(0,40,2)]
    groups += [(j,j+1) for j in range(40,82,2)]
    for k,pair in enumerate(groups):
        for step in range(8):
            im,d,t=screen()
            enemy=rows[pair[0]]['enemy']
            t(28,24,'果蝇脑网   /   静态定向',32)
            t(530,30,'敌人 · 左右对照' if enemy else '友军与背景对照',24,MINT)
            t(1000,30,f'第 {k+1:02} 组   /   共 41 组',22,MUTED)
            for col,j in enumerate(pair):
                r=rows[j]
                x=24+628*col
                title={'marine':'友方士兵','blue':'蓝色友军','empty':'空房'}.get(r['kind'],r['kind'])
                t(x,92,title,26)
                t(x+350,96,'训练中出现过的空房' if r['shared'] else '复眼输入有重复' if r['shared_projection'] else '未重复的测试画面',20,AMBER if r['shared_projection'] else MUTED)
                im.paste(Image.fromarray(imgs[j]).resize((600,450),Image.Resampling.NEAREST),(x,139))
                d.rounded_rectangle((x,604,x+600,755),radius=12,fill=PANEL)
                yaw=sum(r['turns'][:step])*15
                expected=('目标在左' if r['angle']>0 else '目标在右') if r['enemy'] else '应保持静止'
                t(x+16,620,expected,22,BLUE)
                val=('向左' if yaw>0 else '向右')+f' {abs(yaw):.2f}°' if abs(yaw)>.001 else '0.00°'
                t(x+215,618,val,26,MINT)
                if step==7: t(x+520,622,'通过',20,MINT)
                cx=x+300
                d.rectangle((cx-252,686,cx+252,695),fill='#34475b')
                d.rectangle((cx-42,686,cx+42,695),fill='#648295')
                xx=cx-int(np.clip(yaw,-12,12)*21)
                d.line((cx,690,xx,690),width=8,fill=MINT)
                d.ellipse((xx-7,683,xx+7,697),fill=WHITE)
                t(x+16,718,'左',18,MUTED); t(cx-50,718,'中间 ±2°',18,MUTED); t(x+561,718,'右',18,MUTED)
            t(28,787,'固定画面   ·   转向请求为神经读数换算值   ·   标签和横条仅用于回放',20,MUTED)
            t(1052,787,f'第 {step} / 7 次输入',20)
            show(im,5 if step==0 else 12 if step==7 else 2)
    im,d,t=screen()
    t(65,90,'静态定向验收通过',42,MINT)
    t(65,238,'34 / 34 张敌人画面方向正确，48 / 48 张对照保持在 ±2° 内。',30)
    t(65,354,f"原图重复 {sum(r['shared'] for r in rows)} 张，计入复眼投影后共 {sum(r['shared_projection'] for r in rows)} 张输入有重复。",26,MUTED)
    t(65,450,'仅测试固定位置、左右约 15° 的敌人和有外观区别的友军。',26,MUTED)
    t(65,535,'未验证动态追踪、同外观敌友或开火。',26,MUTED)
    t(65,708,'权重校验    '+doc['hash'][:20],20,MINT)
    show(im,55)
    w.release()
    v=cv2.VideoCapture(str(path))
    for j in range(count):
        ok,f=v.read()
        assert ok and f.shape==(840,1280,3)
        if j==92: cv2.imwrite(str(root/'preview.png'),cv2.resize(f,(896,588)))
    assert not v.read()[0]
    v.release()
    print('decoded',count)

if __name__=='__main__':
    render(Path(sys.argv[1]))
