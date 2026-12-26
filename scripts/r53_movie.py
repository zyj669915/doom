"""Post-pass Motion JPEG archive. Every exam trial and every saved step in order."""
from pathlib import Path
import json,sys,numpy as np,struct,io
from PIL import Image,ImageDraw,ImageFont
R=Path('runs/r53')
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
    assert n==152 and len(idx)==16*n
def frames(d,r):
    font=lambda n:ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',n)
    title,info,small=font(35),font(24),font(20)
    z=[np.load(d/(f's{i}.npz' if i<18 else 'last.npz')) for i in range(19)]
    for j in range(0,32,4):
        for i,f in enumerate(z):
            im=Image.new('RGB',(1280,960),'#0c1522');dr=ImageDraw.Draw(im)
            dr.text((34,15),'R53   果蝇连接组  /  白点定向实机复验',font=title,fill='white')
            dr.text((1000,26),f"MAP {r['trials'][j][0]}    步 {i:02}/18",font=info,fill='#69e0cc')
            for u in range(4):
                k=j+u;x=32+(u%2)*620;y=82+(u//2)*410
                q=r['trials'][k][1];e=float(f['err'][k])
                action='结束' if i==18 else {-2:'左转',0:'停止',2:'右转'}[int(f['act'][k])]
                label=f'起始 {q:+d}°   误差 {e:+.3f}°' if q is not None else f'无点对照   偏移 {e:+.3f}°'
                dr.text((x,y),label+'    '+action,font=info,fill='#73ead6' if abs(e)<=2 else '#ffcd86')
                im.paste(Image.fromarray(f['frames'][k]).resize((480,360),Image.Resampling.NEAREST),(x+48,y+41))
            dr.text((34,914),'Freedoom 2   |   固定方位人工白点   |   完整逐步回放 4 步/秒   |   文字仅用于事后评分',font=small,fill='#b1c4dc')
            yield im
if __name__=='__main__':
    tag=sys.argv[1];d=R/('exam_'+tag)
    r=json.loads((d/'result.json').read_text())
    assert r['side']>=22 and r['center']==r['empty_no_motion']==4
    avi(d/'R53.avi',frames(d,r))
