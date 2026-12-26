"""Render verified game frames in chronological order. Metrics are post-hoc only."""
from pathlib import Path
import argparse
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from verify_enemy_exam import verify

TITLES={'left':'左敌 · 右箱','right':'左箱 · 右敌','boxL':'只有左侧箱子','boxR':'只有右侧箱子',
        'empty':'空房间','roomL':'砖墙房间 · 左敌右箱','roomR':'砖墙房间 · 右敌左箱',
        'roomEmpty':'砖墙房间 · 无目标','singleL':'只有左侧敌人','singleR':'只有右侧敌人'}
WHITE='#eef3f9'
MUTE='#a6b6c9'
TEAL='#57e2bf'
FONT={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in (18,20,22,26,32,40,58)}


def render(folder,path):
    worst=verify(folder)
    doc=json.loads((folder/'report.json').read_text(encoding='utf8'))
    if not doc['passed'] or max(worst.values())>2 or not __debug__:
        raise ValueError('Requires ten verified passes')
    if path.exists():
        raise FileExistsError(path)
    size=(1280,720)
    video=cv2.VideoWriter(str(path.resolve()),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),10,size)
    if not video.isOpened():
        video=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,size)
    assert video.isOpened()
    count=0
    for num,(key,t) in enumerate(doc['trials'].items(),1):
        trace=[t['rows'][0]['before']]+[row['after'] for row in t['rows']]
        scale=max(18,max(map(abs,trace)))
        for step,value in enumerate(trace):
            im=Image.new('RGB',size,'#0c1522')
            d=ImageDraw.Draw(im)
            def label(x,y,text,n=22,color=WHITE):
                d.text((x,y),text,font=FONT[n],fill=color,anchor='lt')
            label(40,24,'果蝇连接组   /   静止敌人辨别测试',32)
            label(882,30,f'ViZDoom    •    实机回放     {num:02} / 10',22,TEAL)
            with Image.open(folder/key/f'{step:03}.png') as src:
                im.paste(src.resize((800,600),Image.Resampling.NEAREST),(40,80))
            for x,y in [(440,76),(440,684)]:
                d.line((x-9,y,x+9,y),fill=TEAL,width=4)
            label(882,99,TITLES[key],32)
            label(882,166,'目标角度误差' if t['enemy'] else '相对起点偏转幅度',22,MUTE)
            label(880,207,f'{abs(value):.2f}°',58,TEAL)
            label(882,296,f'第 {step:02} / 40 步',22)
            label(1080,296,'每秒 10 步',20,MUTE)
            def py(v):
                return 408-74*v/scale
            d.rectangle((882,py(2),1234,py(-2)),fill='#134644')
            d.line((882,408,1234,408),fill='#789394')
            pts=[(882+i*8.8,py(v)) for i,v in enumerate(trace[:step+1])]
            if step:
                d.line(pts,fill=TEAL,width=3)
            x,y=pts[-1]
            d.ellipse((x-4,y-4,x+4,y+4),fill=WHITE)
            label(882,490,'绿色区域为 ±2° 容差   /   上正下负',18,MUTE)
            label(882,556,'末 5 步均需对准' if t['enemy'] else '全程保持朝向',22)
            if step==40:
                label(882,603,f'通过    最大偏差 {worst[key]:.4f}°',26,TEAL)
            label(882,659,'仅转向    /    评分数据不参与控制',18,MUTE)
            frame=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
            repeat=10 if step==0 else 16 if step==40 else 1
            for _ in range(repeat):
                video.write(frame)
            count+=repeat
    video.release()
    cap=cv2.VideoCapture(str(path))
    got=0
    while True:
        ok,frame=cap.read()
        if not ok:
            break
        assert frame.shape[:2]==size[::-1]
        got+=1
    cap.release()
    assert got==count
    print(path,count,'frames verified')


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('path',type=Path)
    args=p.parse_args()
    render(args.folder,args.path)
