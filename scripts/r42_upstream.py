"""Compare plasticity vectors against same-seed sham checkpoints."""
from r42_bridge import *
stats={}
for s in seeds:
    a,b,c=[np.load(MB/f'{s}-{k}'/'u6.npy').astype(float) for k in arms]
    np.testing.assert_array_equal(b,np.load(MB/f'{s}-A'/'u4.npy'))
    x=a-b
    y=c-b
    stats[s]=dict(decreased_reward=int(sum(x<0)),decreased_shuffle=int(sum(y<0)),
        relative_gap=float(np.linalg.norm(x-y)/np.linalg.norm(x)),
        cosine=float(x@y/(np.linalg.norm(x)*np.linalg.norm(y))))
save(R/'upstream.json',stats)
print(stats)
