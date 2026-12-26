from r46_train import *
G=Path('runs/r47')
def inputs():
    stop=json.loads((F/'done.json').read_text())['stop']
    return mix(cached('pairs'),cached('train'),stop),cached('dev')
def setup():
    verify()
    G.mkdir(exist_ok=True)
    z=np.load(F/'train_edges.npz')
    selected=np.load(F/'candidate.npz')['indices']
    assert np.array_equal(z['pos'][:256],np.load(F/'edges.npz')['pos'][selected])
    np.savez(G/'edges.npz',**{q:z[q][:256] for q in z.files})
    m=Fast(BASE,G/'edges.npz')
    tc,_=inputs()
    y,j,_=m.calc(tc,np.arange(32))
    np.testing.assert_allclose(y,np.load(F/'frozen_out.npz')['train'],atol=1e-5)
    down=np.isin(m.tar,m.dst)
    print('downstream',sum(down),flush=True)
    assert 0<down.sum()<256
    np.savez(G/'init.npz',y=y,J=j.T*m.g0,down=down)
if __name__=='__main__':setup()
