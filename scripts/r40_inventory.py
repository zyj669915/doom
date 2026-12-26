"""Offline R40 inventory, no fitting or gameplay. Run from D:/doom."""
from pathlib import Path
from collections import defaultdict
import json
import math
import numpy as np
from neural_guard import check

def main():
    base = Path('runs/r37/full4')
    check(base / 'adaptive/calibrated.npz')
    with np.load(base / 'sensitivity.npz', allow_pickle=False) as z:
        assert z['source'].size == z['target'].size == 85000
    dev = {4, 11, 17, 18, 19, 20}
    seen = {}
    groups = defaultdict(set)
    frames = defaultdict(int)
    files = 0
    for root, expected in [(Path('data/r37'),80),(Path('data/r38/train'),68)]:
        paths = sorted(root.glob('m??-r?.json'))
        if len(paths)!=expected:
            raise ValueError(f'Expected {expected} metadata files in {root}, found {len(paths)}')
        for p in paths:
            assert p.with_suffix('.npz').is_file()
            files += 1
            for r in json.loads(p.read_text(encoding='utf-8-sig')):
                m = r['map']
                assert 1 <= m <= 28 and r['fov'] == 90
                split = 'dev' if m in dev else 'train'
                h = r['hash']
                if h in seen:
                    assert seen[h] == split, 'cross-split duplicate RGB'
                    continue
                seen[h] = split
                objs = r['objects']
                if not objs:
                    kind = 'empty'
                elif len(objs) == 1:
                    o = objs[0]
                    a = math.degrees(math.atan((159.5-o['cx'])/160))
                    size = min(o['w'],o['h'])
                    if size >= 24 and 8 <= abs(a) <= 30:
                        kind = 'easy_left' if a > 0 else 'easy_right'
                    elif size >= 12 and abs(a) <= 2:
                        kind = 'center'
                    else:
                        continue
                else:
                    continue
                groups[split,kind].add((m,r['route']))
                frames[split,kind] += 1
    print('Metadata files',files,'unique hashes',len(seen))
    for split in ['train','dev']:
        for k in ['easy_left','easy_right','center','empty']:
            key = split,k
            print(split,k,'frames',frames[key],'map-route groups',len(groups[key]))

if __name__ == '__main__':
    main()
