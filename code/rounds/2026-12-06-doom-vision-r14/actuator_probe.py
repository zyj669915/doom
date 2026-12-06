"""R15 engine-only scale/polarity check, before replaying frozen neural weights."""
import argparse,json
from pathlib import Path
import numpy as np
from arena import Arena,Layout,sweep,wrap,FOV,INTERFACE_VERSION
from colour_controller import DEFAULT_ROOT
from controller import eye_directions


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    arena=Arena(Layout('r15_actuator',61005,0,target=False),output/'maps')
    report=dict(interface_version=INTERFACE_VERSION,fov_requested=FOV,forward=[],turn=[])
    try:
        directions=eye_directions(DEFAULT_ROOT,1771);_,scan=sweep(arena,directions)
        report['scan']=scan
        for d in (0.,.2,.684,1.14,1.92,5.,10.,19.):
            start=arena.pose();got=arena.forward_to(d);end=arena.pose()
            motion=float(np.linalg.norm(end[:2]-start[:2]))
            report['forward'].append(dict(request=d,reported=got,actual_motion=motion,pulses=arena.last_forward_pulses,
                                          error=motion-d,pulses_absent=not arena.last_forward_pulses))
        for d in (-40.,-5.,-2.,2.,5.,40.):
            before=arena.pose();residual=arena.turn_to(before[2]+d);after=arena.pose();delta=float(wrap(after[2]-before[2]))
            report['turn'].append(dict(request=d,actual=delta,residual=float(residual),sign_correct=bool(np.sign(delta)==np.sign(d))))
    finally:arena.close()
    report['gates']=dict(zero_no_pulse=all(r['pulses_absent'] and r['actual_motion']<.2 for r in report['forward'] if r['request']<=.2),
                          fine_motion=all(r['actual_motion']<max(3.,2*r['request']) for r in report['forward'] if .2<r['request']<2.),
                          all_turn_signs=all(r['sign_correct'] for r in report['turn']))
    (output/'probe.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report['gates'],indent=2));print('coverage',scan['covered'],'/',scan['columns'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
