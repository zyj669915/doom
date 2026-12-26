"""Verify all live runs from one neural checkpoint before generating any video."""
from live_aim import *
from static_enemy import load_npz
import sys

def verify(root,model):
    if not __debug__:raise ValueError('Assertions required')
    check(model)
    expected=hashlib.sha256(model.read_bytes()).hexdigest()
    results={};reports={};movies={}
    rooms=set()
    for name,case in suite().items():
        path=root/name
        d=read_json(path/'report.json')
        rooms.add(d['brick'])
        assert d['hash']==expected and d['case']==case
        rows=d['rows']
        frame=load_npz(path/'frames.npz')['frames']
        assert frame.shape==(N+1,240,320,3) and frame.dtype==np.uint8
        for j,r in enumerate(rows):
            assert abs(r['x']-48)<.1 and abs(r['y'])<.1
            assert abs(arena.wrap(-r['yaw'])-r['error'])<1e-6
            if j<N:
                assert abs(r['command'])<=1
                assert rows[j+1]['tic']-r['tic']>=5
        summary=assess(rows,case)
        assert d['summary']==summary
        results[name]=summary
        reports[name]=hashlib.sha256((path/'report.json').read_bytes()).hexdigest()
        movies[name]=hashlib.sha256((path/'frames.npz').read_bytes()).hexdigest()
    assert len(results)==40 and len(rooms)==1
    enemy=[s for s in results.values() if 'first' in s]
    control=[s for s in results.values() if 'drift' in s]
    passed=sum(s['passed'] for s in results.values())
    overview=dict(total=len(results),passed=passed,enemy=sum(s['passed'] for s in enemy),
                  controls=sum(s['passed'] for s in control),peak_drift=max(s['drift'] for s in control),
                  peak_last8=max(s['last8'] for s in enemy),mean_final=float(np.mean([s['final'] for s in enemy])),
                  stopped=sum(s['stop'] for s in results.values()))
    print(overview)
    save_json(root/'audit.json',dict(stats=overview,cases=results,hash=expected,brick=rooms.pop(),
              reports=reports,movies=movies,model=str(model)))
    if passed!=40:raise RuntimeError('Live suite failed')
if __name__=='__main__':verify(*map(Path,sys.argv[1:]))
