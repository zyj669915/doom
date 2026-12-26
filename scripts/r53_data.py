from r52_data import *
from r41_fast import Kernel
from r37_data import sensor,retina
from r37_brain import visual
import vizdoom as v
R=Path('runs/r53'); R.mkdir(exist_ok=True)
train=sorted({r['m'] for r in records('train')})
dev=[4,11,17,18,19,20]
assert not set(train)&set(dev)
def game(tag):
    pkg=Path(v.__file__).parent
    g=v.DoomGame()
    g.load_config(str(pkg/'scenarios/freedoom2.cfg'))
    g.set_doom_game_path(str(pkg/'freedoom2.wad'))
    g.set_doom_config_path(str((R/(tag+'.ini')).resolve()))
    g.set_labels_buffer_enabled(False)
    g.set_window_visible(False);g.set_sound_enabled(False)
    g.set_screen_resolution(v.ScreenResolution.RES_320X240)
    g.set_screen_format(v.ScreenFormat.RGB24)
    g.set_available_buttons([v.Button.TURN_LEFT_RIGHT_DELTA])
    g.set_seed(531);g.init()
    return g
def start(g,k):
    g.set_doom_map('MAP%02d'%k);g.new_episode()
def dot(im,x):
    a=im.copy()
    if x is not None:
        yy,xx=np.ogrid[:240,:320];a[(xx-159.5+x)**2+(yy-120)**2<=324]=255
    return a
def encode(m,images):
    if not hasattr(m,'proj'):
        m.proj=sensor(m.net.directions,4)
        if not hasattr(m.rt.W,'args'):m.rt.W=Kernel(m.rt.W)
    M,mask=m.proj
    a=np.stack([retina(M,mask,r) for r in images])
    return a,visual(m.rt,a,np.tile(mask,(len(a),1))),mask
def bank():
    g=game('bank');imgs=[];maps=[]
    for k in train:
        start(g,k)
        for i in range(12):
            imgs.append(g.get_state().screen_buffer.copy());maps.append(k)
            g.make_action([30])
    g.close()
    ids=np.random.default_rng(531).permutation(len(imgs))[:256]
    np.savez(R/'train.npz',im=np.array(imgs)[ids],maps=np.array(maps)[ids])
def main():
    if not (R/'train.npz').exists():bank()
    ims=np.load(R/'train.npz')['im']
    m=Fast(BASE,EDGE)
    for i in range(36):
        p=R/f'b{i}.npz'
        if p.exists():continue
        if i<32:
            frames=ims[i*8:i*8+8]
            dx=[9,13,18,24,32,43,56,68,80,90]
            offsets=[[dx[(8*i+j)%10],-dx[(8*i+j)%10],[-4,0,4,0][(j+i)%4],None] for j in range(8)]
        else:
            frames=[np.load(D/'frames'/(r['hash']+'.npy')) for r in bg('dev')[(i-32)*8:(i-31)*8]]
            offsets=[[q,-q,0,None] for q in [11,15,21,28,37,51,64,76]]
        imgs=[dot(f,x) for f,xx in zip(frames,offsets) for x in xx]
        a,b,mask=encode(m,imgs)
        z=record(m,a,b,mask)
        tmp=p.with_suffix('.tmp.npz');np.savez(tmp,x=np.array(offsets,float).ravel(),**z);tmp.replace(p)
        print(i,time.strftime('%H:%M:%S'),flush=True)
if __name__=='__main__':main()
