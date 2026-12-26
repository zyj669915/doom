from r48_inventory import *
import hashlib,numpy as np,sys
from r37_data import sensor,retina,eye_directions,DEFAULT_ROOT

def project(rows):
    cache=F/'rgb';cache.mkdir(exist_ok=True)
    M,mask=sensor(eye_directions(DEFAULT_ROOT,1771),4)
    np.save(F/'mask.npy',mask)
    paths=defaultdict(list)
    for r in rows:
        if not (cache/(r['hash']+'.npy')).exists():paths[r['path']].append(r)
    for i,(p,records) in enumerate(paths.items()):
        with np.load(Path(p).with_suffix('.npz')) as z:frames=z['frames']
        for r in records:
            im=frames[r['idx']]
            assert hashlib.sha256(im).hexdigest()==r['hash']
            np.save(cache/(r['hash']+'.npy'),retina(M,mask,im))
        if i%50==0:print(i,len(paths),flush=True)
if __name__=='__main__':
    if 'pre' in sys.argv:
        from r48_pairs import assemble
        project(assemble(True)+assemble(False))
    else:
        for tag in ['dev','train']:project(json.loads((F/(tag+'.json')).read_text()))
