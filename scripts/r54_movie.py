"""Post-pass Motion JPEG archive. Every exam trial and every saved step in order."""
from pathlib import Path
import json,sys,numpy as np,struct,io
from PIL import Image,ImageDraw,ImageFont
R=Path('runs/r54')
def chunk(k,v):return k+struct.pack('<I',len(v))+v+b'\0'*(len(v)%2)
def pack(fmt,*v):return struct.pack('<'+fmt,*v)
def avi(path,imgs,w=1280,h=960,fps=4):
    body=bytearray();idx=bytearray();n=0
    for im in imgs:
        assert im.size==(w,h)
        buf=io.BytesIO();im.save(buf,'JPEG',quality=92,subsampling=0)
        data=buf.getvalue();idx+=pack('4sIII',b'00dc',16,len(body)+4,len(data));body+=chunk(b'00dc',data);n+=1
    main=pack('14I',1000000//fps,w*h*3*fps,0,16,n,0,1,w*h*3,w,h,0,0,0,0)
    st=pack('4s4sIHH8I4h',b'vids',b'MJPG',0,0,0,0,1,fps,0,n,w*h*3,0xffffffff,0,0,0,w,h)
    fmt=pack('IiiHH4sIiiII',40,w,h,1,24,b'MJPG',w*h*3,0,0,0,0)
    hd=chunk(b'LIST',b'hdrl'+chunk(b'avih',main)+chunk(b'LIST',b'strl'+chunk(b'strh',st)+chunk(b'strf',fmt)))
    path.write_bytes(chunk(b'RIFF',b'AVI '+hd+chunk(b'LIST',b'movi'+body)+chunk(b'idx1',idx)))
    assert n==200 and len(idx)==16*n

def frames(d):
    cases=json.loads((d/'done.json').read_text())['cases']
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
    title,info,small=font(34),font(22),font(20)
    for j in range(0,32,4):
        for i in range(25):
            with np.load(d/f'{i}.npz') as z:
                imgs=z['frames']
                im=Image.new('RGB',(1280,960),'#0c1522');dr=ImageDraw.Draw(im)
                dr.text((34,15),'R54   果蝇连接组  /  移动白点追踪与停稳',font=title,fill='white')
                dr.text((920,25),f"{cases[j][0]}    第 {i:02}/24 步",font=info,fill='#69e0cc')
                for u in range(4):
                    k=j+u;x=32+(u%2)*620;y=82+(u//2)*410
                    _,p,s=cases[k];e=float(z['err'][k])
                    action='结束' if i==24 else {-2:'左转',0:'停止',2:'右转'}[int(z['act'][k])]
                    label=['变速','折返','双折返','无点','居中'][p]
                    phase=('向左' if s>0 else '向右')+'起步' if s else '对照'
                    if i>=16 and s:phase='光点已停'
                    dr.text((x,y),f'{label}  {phase}    偏差 {e:+.2f}°    {action}',font=info,fill='#73ead6' if abs(e)<=2 else '#ffcd86')
                    im.paste(Image.fromarray(imgs[k]).resize((480,360),Image.Resampling.NEAREST),(x+48,y+41))
                dr.text((34,914),'Freedoom 1   |   人工白点   |   全部 32 局逐步回放 4 步/秒   |   文字仅用于事后评分',font=small,fill='#b1c4dc')
                yield im
if __name__=='__main__':
    d=R/'exam'
    assert json.loads((d/'score.json').read_text())['passed']
    path=d/'R54.avi'
    avi(path,frames(d))
    a=path.read_bytes();i=a.index(b'movi');j=a.rindex(b'idx1')
    assert len(a)-j==8+200*16
    for k in range(200):
        _,_,pos,n=struct.unpack_from('<4sIII',a,j+8+k*16)
        p=i+pos;assert a[p:p+4]==b'00dc'
        im=Image.open(io.BytesIO(a[p+8:p+8+n]));im.load();assert im.size==(1280,960)
        if k==9:im.resize((640,480)).save(d/'preview.jpg')
    print('verified',k+1)
