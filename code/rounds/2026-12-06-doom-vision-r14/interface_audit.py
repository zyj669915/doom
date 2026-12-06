"""Offline R15 audit: actual graph and frozen weight identity, no engine claims."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from arena import project_views,NEUTRAL_RGB,INTERFACE_VERSION
from colour_controller import ColourConnectome


def run(source,output):
    old=json.loads((source/'report.json').read_text(encoding='utf-8'));p=old['settings']
    net=ColourConnectome(p['root'],readout=p['readout'],baseline=NEUTRAL_RGB,colour=not p['grayscale'])
    with np.load(source/'readout.npz',allow_pickle=False) as z:
        np.testing.assert_array_equal(z['body_ids'],net.body_ids[net.outputs])
        w=z['weight'].copy()
    img=np.full((240,320,3),round(NEUTRAL_RGB*255),np.uint8)
    results={}
    for fov in (90,120):
        views=[(img,np.array([48,0,41,yaw,pitch,fov])) for pitch in (0,30,-50) for yaw in range(0,360,60)]
        rgb,mask=project_views(net.directions,views,0)
        a=rgb.copy();b=rgb.copy();a[~mask]=1.;b[~mask]=0.
        da=net.drive(a,visible=mask);db=net.drive(b,visible=mask)
        # Compare original .5 fill with corrected explicit mask on neutral scene.
        old_rgb=rgb.copy();old_rgb[~mask]=.5
        old_drive=net.drive(old_rgb)
        state=net.step_rgb(a,net.state(),5,visible=mask)
        action=(state[net.outputs].T@w)[0]
        results[str(fov)]=dict(covered=int(mask.sum()),total=len(mask),artificial_drive_before=float(np.max(abs(old_drive))),
                               masked_drive_max=float(np.max(abs(da))),masked_white_black_drive_difference=float(np.max(abs(da-db))),
                               frozen_blank_action=action.tolist())
        if results[str(fov)]['masked_white_black_drive_difference']!=0.:raise RuntimeError('Masked pixels affect neural input')
    result=dict(interface=INTERFACE_VERSION,engine='offline_geometry_only',readout_sha256=hashlib.sha256((source/'readout.npz').read_bytes()).hexdigest(),
                graph_manifest_sha256=net.stats['graph_manifest_sha256'],training_steps=0,results=results)
    with output.open('x',encoding='utf-8') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);p.add_argument('output',type=Path);a=p.parse_args();run(a.source,a.output)
