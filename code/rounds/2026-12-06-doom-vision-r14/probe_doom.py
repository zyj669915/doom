"""Fast real-engine preflight: full RGB coverage, calibrated yaw, forward and rest."""
import argparse,json
from pathlib import Path
import numpy as np
from arena import Arena,Layout,sweep,wrap
from colour_controller import DEFAULT_ROOT
from controller import eye_directions


def run(output):
    output.mkdir(parents=True,exist_ok=False)
    directions=eye_directions(DEFAULT_ROOT,1771)
    report={}
    for sign in (-1,1):
        a=Arena(Layout(f'colour_{sign}',512+sign,sign*105),output/'maps')
        try:
            x=a.pose();rgb,scan=sweep(a,directions)
            # Observer-only calibration, not a control input. A known green wall
            # panel must appear in the correct eye-ray side.
            chroma=rgb[:,1]-np.maximum(rgb[:,0],rgb[:,2]);left=float(chroma[directions[:,1]>0].max());right=float(chroma[directions[:,1]<0].max())
            if max(left,right)<.05 or (left>right)!=(sign>0):
                raise RuntimeError(f'RGB panel side calibration failed: {left}, {right}')
            a.act([sign*.6,0]);yaw=float(wrap(a.pose()[2]-x[2]))
            if np.sign(yaw)!=sign:raise RuntimeError('Engine yaw polarity failed')
            p=a.pose();a.act([0,.5]);moved=float(np.linalg.norm(a.pose()[:2]-p[:2]))
            q=a.pose();a.act([0,0]);rest=float(np.linalg.norm(a.pose()[:2]-q[:2]))
            if moved<1 or rest>.1:raise RuntimeError('Forward/rest calibration failed')
            report[str(sign)]={'scan':scan,'left_green':left,'right_green':right,'signed_turn':yaw,'forward_distance':moved,'rest_drift':rest}
            np.save(output/f'eye_rgb_{sign}.npy',rgb)
            np.save(output/f'eye_visible_{sign}.npy',np.asarray(scan['visible_mask'],dtype=bool))
        finally:a.close()
    (output/'probe.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);run(p.parse_args().output)
