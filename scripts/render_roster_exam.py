"""Audit the complete static test and render only when all required scenes pass."""
import json,hashlib,argparse
from pathlib import Path
import numpy as np
from PIL import Image,ImageFont,ImageDraw
import cv2


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def verify(model,folders):
    rule=read(model/'decision.json')
    assert hashlib.sha256((model/'vision.npz').read_bytes()).hexdigest()==rule['model']
    groups={}
    for name in folders:
        root=Path('runs')/('r28-hold-'+name)
        report=read(model/(root.name+'-test.json'))
        meta=read(root/'config.json')
        assert meta==report['config'] and report['rule']==rule and meta['test']
        roster={int(k):v for k,v in meta['roster'].items()}
        assert len(roster)==17 and meta['friend']==9104
        count=3 if meta['mixed'] else 7
        records={(r['label'],r['index']):r for r in report['rows']}
        assert len(records)==len(report['rows'])==19*count
        for k in [*roster,9104,0]:
            p=root/f'{k}.npz'
            assert hashlib.sha256(p.read_bytes()).hexdigest()==read(p.with_suffix('.sha256.json'))['sha256']
            with np.load(p) as z:
                assert z['frames'].shape==(count,240,320,3)
                for i,angle in enumerate(z['angles']):
                    r=records[k,i]
                    assert abs(angle-r['angle'])<1e-5
                    detected=r['score']>rule['threshold']
                    assert detected==r['found']
                    degrees=np.degrees(np.arctan2(159.5-r['x'],160/np.sqrt(3)))
                    assert abs(r['bearing']-degrees)<1e-5
                    passed=(detected and r['kind']==k and abs(degrees-angle)<=2) if k in roster else not detected
                    if not passed or not r['passed']:
                        raise ValueError((name,k,i,r))
        groups[name]=(root,records)
    return roster,groups


def movie(model,folders,path):
    if not __debug__ or path.exists():
        raise ValueError('Check assertions and use a new path')
    roster,groups=verify(model,folders)
    flat,room,left,right=folders[:4]
    assert not read(groups[flat][0]/'config.json')['room'] and read(groups[room][0]/'config.json')['room']
    for s,n in [(1,left),(-1,right)]:
        meta=read(groups[n][0]/'config.json')
        assert meta['mixed'] and meta['side']==s
    size=(1440,900)
    writer=cv2.VideoWriter(str(path.resolve()),cv2.CAP_MSMF,cv2.VideoWriter_fourcc(*'H264'),10,size)
    if not writer.isOpened():
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),10,size)
    assert writer.isOpened()
    fonts={n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n) for n in (18,20,22,24,28,32,36,46)}
    white='#edf4f9'; teal='#62e4c1'; light='#b8c8dd'
    count=0
    def label(x,y,t,n=24,c=white):
        d.text((x,y),t,font=fonts[n],fill=c,anchor='lt')
    def show(n):
        nonlocal count
        frame=cv2.cvtColor(np.asarray(im),cv2.COLOR_RGB2BGR)
        for _ in range(n):
            writer.write(frame)
        count+=n
    def panel(key,k,i,x,title):
        d.rectangle((x,140,x+640,756),fill='#0b1523')
        root,rows=groups[key]
        r=rows[k,i]
        with np.load(root/f'{k}.npz') as z:
            game=Image.fromarray(z['frames'][i]).resize((640,480),Image.Resampling.NEAREST)
        im.paste(game,(x,196))
        label(x,151,title,24,light)
        if r['found']:
            px=int(x+r['x']*2)
            d.polygon([(px-10,208),(px+10,208),(px,222)],fill=teal)
            d.polygon([(px-10,664),(px+10,664),(px,650)],fill=teal)
            label(x,706,'检出   '+roster[r['kind']],24,teal)
            label(x+425,707,f"误差   {r['error']:.2f}°",22,white)
        else:
            label(x,706,'未检出敌人',24,teal)
    total=sum(len(rows) for _,rows in groups.values())
    pos=sum(r['found'] for _,rows in groups.values() for r in rows.values())
    for j,k in enumerate([9104,0,*roster]):
        im=Image.new('RGB',size,'#0b1523')
        d=ImageDraw.Draw(im)
        label(58,37,'果蝇视觉   /   静态敌友辨别',36)
        label(58,94,'ViZDoom 实机截图   ·   样例回放与全套成绩   ·   不执行转向或开火',20,light)
        label(1140,51,f'R28    /    {j+1:02}  /  19',28,teal)
        if k in roster:
            panel(left,k,0,56,'敌人在左，友方士兵在右')
            panel(right,k,0,744,'友方士兵在左，敌人在右')
        else:
            panel(flat,k,3,56,'仅友方士兵' if k else '灰色空房间')
            panel(room,k,4,744,'仅友方士兵' if k else '砖墙空房间')
        d.line((56,773,1384,773),fill='#3c526c')
        label(56,800,'绿色三角标出模型估计的水平方向，标注在识别后添加。',22,light)
        label(56,845,'友军为外观不同的士兵。另测同外观换阵营时会误报，不计入右侧分数。',20,light)
        label(1130,803,f'{total} / {total}  通过',28,teal)
        label(1130,845,'固定视角与外观测试',20,light)
        show(28)
        if k in roster:
            panel(flat,k,3,56,'灰房间 · 单个敌人')
            panel(room,k,4,744,'砖墙房间 · 单个敌人')
            show(20)
    controls=read(model/'identity-control.json')
    assert len(controls)==21 and all(r['found'] for r in controls)
    root,_=groups[flat]
    a,b=[np.load(root/f'{k}.npz')['frames'][0] for k in (3001,-3001)]
    assert np.array_equal(a,b)
    im=Image.new('RGB',size,'#0b1523')
    d=ImageDraw.Draw(im)
    label(56,38,'额外对照   /   同外观换阵营',36)
    label(56,93,'原考场没有同外观友军。此处仅切换引擎阵营标志，画面不变。',22,light)
    for x,fr,title,result,c in [(56,a,'敌对 DoomImp','检出敌人   ·   正确',teal),
                                 (744,b,'友方 DoomImp','检出敌人   ·   误报','#ffad87')]:
        label(x,151,title)
        im.paste(Image.fromarray(fr).resize((640,480),Image.Resampling.NEAREST),(x,196))
        label(x,706,result,24,c)
    label(56,800,'额外 21 张同外观友军全部误报。仅凭这些画面无法区分阵营，不能据此自动开火。',24,white)
    show(60)
    writer.release()
    cap=cv2.VideoCapture(str(path))
    frames=0
    while True:
        ok,a=cap.read()
        if not ok:
            break
        assert a.shape==(900,1440,3)
        frames+=1
    cap.release()
    assert frames==count
    print(frames,total,pos,total-pos)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    p.add_argument('path',type=Path)
    p.add_argument('--folders',nargs='+',default=['flat','room','left','right','fresh'])
    args=p.parse_args()
    movie(args.model,args.folders,args.path)

