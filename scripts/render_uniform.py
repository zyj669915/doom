"""Audited slideshow of the 65 uniform trials and one explicitly separate failure control."""
import argparse
from pathlib import Path
import hashlib
from PIL import Image,ImageDraw,ImageFont
import cv2
import numpy as np
from render_roster_exam import verify,read


def video(model,path):
    if not __debug__ or path.exists():
        raise ValueError('Require assertions and a new output file')
    verify(model,['flat','room','left','right','fresh'])
    trials=[]
    for name,n in [('r29-test',39),('r29-blind',26)]:
        r=read(model/(name+'.json'))
        assert r['model']==read(model/'decision.json')['model']
        folder=Path(r['source'])
        f=folder/'frames.npz'
        assert hashlib.sha256(f.read_bytes()).hexdigest()==read(f.with_suffix('.sha256.json'))['sha256']
        frames=np.load(f)['frames']
        assert len(r['rows'])==n==len(frames)
        for img,row,truth in zip(frames,r['rows'],read(folder/'cases.json')['rows'],strict=True):
            assert all(row[k]==v for k,v in truth.items())
            p=row['after']
            assert p['passed'] and p['found']==bool(row['side'])
            if p['found']:
                assert p['kind']==3001 and abs(p['bearing']-row['enemy'])<=2
            trials.append((img,row))
    controls=read(model/'identity-control.json')
    assert len(controls)==21 and all(r['found'] for r in controls)
    root=Path('runs/r28-hold-flat')
    a,b=[np.load(root/(k+'3001.npz'))['frames'][0] for k in ('','-')]
    assert np.array_equal(a,b)
    w=cv2.VideoWriter(str(path.resolve()),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),10,(1280,800))
    if not w.isOpened():
        w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,(1280,800))
    assert w.isOpened()
    fonts={i:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',i) for i in (19,21,24,28,34,40)}
    green='#61e5c3'
    grey='#adc3d8'
    white='#f2f6fa'
    red='#ffa783'
    def txt(x,y,t,n=24,c=white):
        d.text((x,y),t,font=fonts[n],fill=c,anchor='lt')
    count=0
    def hold(n):
        nonlocal count
        frame=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        for _ in range(n):
            w.write(frame)
        count+=n
    for i,(img,r) in enumerate(trials,1):
        im=Image.new('RGB',(1280,800),'#0d1725')
        d=ImageDraw.Draw(im)
        txt(40,29,'果蝇视觉   /   同种角色的敌友辨别',34)
        txt(922,37,f'R29    ·    实机静帧    {i:02} / 65',21,green)
        im.paste(Image.fromarray(img).resize((800,600),Image.Resampling.NEAREST),(40,100))
        p=r['after']
        if p['found']:
            px=round(40+2.5*p['x'])
            for y,s in ((126,1),(676,-1)):
                d.polygon([(px-11,y),(px+11,y),(px,y+14*s)],fill=green)
        txt(875,110,'距离复验' if i>39 else '标准测试',28)
        txt(875,164,('砖墙房间' if r['brick'] else '灰色房间')+f"    /    距离 {r['distance']}",21,grey)
        txt(875,235,'场景真值',21,grey)
        txt(875,275,{0:'仅有蓝色友军',1:'左敌 · 右友',-1:'左友 · 右敌'}[r['side']],28)
        txt(875,355,'模型输出',21,grey)
        txt(875,399,'检出 DoomImp' if p['found'] else '未报敌',34,green)
        if p['found']:
            txt(875,466,f"水平误差   {p['error']:.2f}°",24)
        txt(875,549,'扩充友军样本前',21,grey)
        txt(875,593,'正确' if r['before']['passed'] else '误报',28,grey if r['before']['passed'] else red)
        txt(40,732,'蓝色来自实验地图渲染。绿色三角为事后标注。没有转向或开火。',21,grey)
        hold(20 if r['view']==0 else 7)
    im=Image.new('RGB',(1280,800),'#0d1725')
    d=ImageDraw.Draw(im)
    txt(40,42,'无队色对照   /   画面相同，阵营不同',34)
    for x,t in [(40,'敌方   ·   正确报敌'),(660,'友方   ·   错误报敌')]:
        im.paste(Image.fromarray(a if x==40 else b).resize((580,435),Image.Resampling.NEAREST),(x,123))
        txt(x,583,t,24,green if x==40 else red)
    txt(40,660,'有蓝色队服的 65 项全部通过。取消队色后，21 张同外观友军全部误报。',28)
    txt(40,727,'当前识别仅依赖可见外观，不能判断隐藏阵营。',21,grey)
    hold(65)
    w.release()
    cap=cv2.VideoCapture(str(path))
    got=0
    while True:
        ok,img=cap.read()
        if not ok:
            break
        assert img.shape==(800,1280,3)
        got+=1
    cap.release()
    assert got==count
    print('verified',got)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    video(args.model,args.out)

