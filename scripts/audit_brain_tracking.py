"""Audit brain-only runs. No visual recognition or external turn controller imported."""
import sys
import hashlib
import numpy as np
from brain_tracking import score,Path,suite,save_json
from static_enemy import read_json,load_npz

def audit(out,folders):
    if not __debug__:
        raise RuntimeError('Assertions required')
    assert not set(sys.modules).intersection({'tracker','track_contrast','roster_vision'})
    data={}
    for folder in folders:
        results={}
        model=None
        for report in sorted(folder.glob('*/report.json')):
            doc=read_json(report)
            if not model:
                model=Path(doc['model'])
            assert model==Path(doc['model'])
            name=report.parent.name
            case=suite()[name].copy()
            rows=doc['rows']
            assert len(rows)==case.pop('steps') and case==doc['case']
            assert len(load_npz(report.parent/'frames.npz')['frames'])==len(rows)+1
            for j,r in enumerate(rows):
                if j:
                    assert r['before']==rows[j-1]['after']
                assert abs(r['command'])<=1.
                assert r['after']['tic']>=r['before']['tic']+5
                assert ('R30Mover' in r['before']['actors'])==bool(case['kind'])
                assert ('R30Friend' in r['before']['actors'])==bool(case.get('ally','blue'))
            s=score(rows)
            assert s==doc['summary']
            results[name]=s
        assert results
        w=load_npz(model)
        assert np.all(w['gain']>0) and np.all(w['original']!=0)
        data[folder.name]=dict(model=str(model),edges=len(w['gain']),
            sha256=hashlib.sha256(model.read_bytes()).hexdigest(),cases=results,
            passed=sum(r['passed'] for r in results.values()))
    save_json(out,data)

if __name__=='__main__':
    audit(Path(sys.argv[1]),list(map(Path,sys.argv[2:])))
