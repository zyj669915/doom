from r47_train import *
def main():
    rows=[r for p in json.loads((G/'supplement.json').read_text()) for r in p]
    imgs=[]
    for r in rows:
        with np.load(Path(r['path']).with_suffix('.npz')) as z:im=z['frames'][r['idx']]
        assert hashlib.sha256(im).hexdigest()==r['hash']
        imgs.append(im)
    m=Fast(BASE,G/'edges.npz')
    c=prepare(m,imgs)
    t=np.sign([r['bearing'] for r in rows]);assert np.all(t[::2]==1) and np.all(t[1::2]==-1)
    other=np.array([r['name']!='Zombieman' for r in rows])
    result={}
    for tag in ['frozen','sup','both','sup_up','sup_down']:
        v=SimpleNamespace(W=m.raw.copy())
        apply_checkpoint(v,BASE if tag=='frozen' else G/'verified'/(tag+'.npz'))
        m.net.W.data[m.pos]=v.W.data[m.pos]
        np.testing.assert_array_equal(v.W.data,m.net.W.data)
        y=run(m,c)[0]
        result[tag]=dict(all=score(y,t),other=score(y[other],t[other]))
        np.save(G/(tag+'_extra.npy'),y)
        print(tag,result[tag],flush=True)
    save(G/'extra.json',result)
if __name__=='__main__':main()
