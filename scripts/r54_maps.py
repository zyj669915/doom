import hashlib,struct,re,json,vizdoom
from pathlib import Path
def inspect(path):
    b=path.read_bytes()
    n,o=struct.unpack_from('<II',b,4)
    maps={}
    name=None
    for i in range(n):
        a,l,s=struct.unpack_from('<II8s',b,o+16*i)
        s=s.rstrip(b'\0').decode('ascii',errors='ignore')
        if re.fullmatch(r'MAP\d\d|E\dM\d',s):
            name=s;maps[name]={}
        if name and s in ('VERTEXES','LINEDEFS','SECTORS'):
            maps[name][s]=hashlib.sha256(b[a:a+l]).hexdigest()
    return maps
pkg=Path(vizdoom.__file__).parent
a,b=[inspect(pkg/f'freedoom{i}.wad') for i in [1,2]]
test={k:a[k] for k in ('E1M1','E2M2','E3M3','E4M4')}
assert all(len(x)==3 and x not in b.values() for x in test.values())
Path('runs/r54/geometry.json').write_text(json.dumps(dict(test=test,previous=b),indent=2))
print(list(test),len(b))
