"""Recover only the preregistered author matrix rows and rerun the exact local motif."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

from anatomy import save
from local_reference import T_AXIS, rate_port
from rhythm import score,phase

BASE='https://raw.githubusercontent.com/smpuglie/Pugliese_2026/10e7661bf414ba7b4c2edf795cd36d0f878c17c0/'
W_PATH='data/imac%20t1%20connectome%20data/W_20260210_vncRoisOnly.csv'
W_BYTES=74479722
ROWS=4310
CORE=np.asarray([10056,800173,800863,800374,801884],dtype=np.int64)


def request_window(start,end):
    with urllib.request.urlopen(urllib.request.Request(BASE+W_PATH,headers={'Range':f'bytes={start}-{end}'}),timeout=22) as r:
        actual=r.headers.get('Content-Range')
        if r.status!=206 or actual!=f'bytes {start}-{end}/{W_BYTES}':
            raise RuntimeError(f'Unexpected range reply {r.status}: {actual}')
        raw=r.read(end-start+1)
    if len(raw)!=end-start+1:
        raise RuntimeError('Incomplete byte range')
    return raw


def get_author_rows(out,table):
    head=request_window(0,52_000)
    header=next(csv.reader([head.splitlines()[0].decode()]))
    if header[0]!='bodyId_pre' or len(header)!=ROWS+1:
        raise RuntimeError('Unexpected matrix orientation or width')
    offsets={int(k):i for i,k in enumerate(table.bodyId)}
    def get(body):
        nominal=int((offsets[body]+1)*W_BYTES/(ROWS+1))
        for padding in (120_000,280_000):
            start=max(0,nominal-padding); end=min(W_BYTES-1,nominal+padding)
            values=request_window(start,end)
            lines=values.splitlines()[1:-1]
            for line in lines:
                if line.startswith(f'{body},'.encode()):
                    parsed=next(csv.reader([line.decode()]))
                    if len(parsed)!=len(header):
                        continue
                    path=out/f'row_{body}.csv'
                    path.write_bytes(head.splitlines()[0]+b'\n'+line+b'\n')
                    return body,np.asarray(list(map(float,parsed[1:]))),dict(range=[start,end],body_id=body,
                               response_sha256=hashlib.sha256(values).hexdigest(),row_sha256=hashlib.sha256(line).hexdigest())
        raise RuntimeError(f'Could not find row for body {body}')
    with ThreadPoolExecutor(max_workers=3) as pool:
        output=list(pool.map(get,CORE.tolist()))
    return pd.DataFrame({k:r for k,r,_ in output},index=np.asarray(header[1:],dtype=np.int64)).T, [m for _,_,m in output]


def main(out,ext,mapped):
    out.mkdir(parents=True,exist_ok=False)
    table=pd.read_csv(ext/'files/wTable_20260210_vncRoisOnly.csv')
    matrix,provenance=get_author_rows(out,table)
    native=dict(np.load(mapped/'motor_graph.npz'))
    global_pos={int(k):j for j,k in enumerate(native['body_ids'])}
    motor=[int(k) for k in native['body_ids'][native['T1L_motor']] if int(k) in matrix.columns]
    source=table.set_index('bodyId')
    rows=np.r_[CORE,motor]
    used_size=source.loc[rows,'size'].to_numpy(float)
    median=float(np.nanmedian(table['size']))
    size=np.where(np.isfinite(used_size)&(used_size>0),used_size/median,1.)
    core_v09=matrix.loc[CORE,CORE].to_numpy()
    core_local= native['contact_count'][[global_pos[int(i)] for i in CORE]][:,[global_pos[int(i)] for i in CORE]]*native['neuronal_sign'][[global_pos[int(i)] for i in CORE],None]
    result=dict(author_commit='10e7661bf414ba7b4c2edf795cd36d0f878c17c0',url=BASE+W_PATH,ranges=provenance,
                table5_primary_E1_E2_I2_body_ids=CORE[[1,2,3]].tolist(),T1L_motor_readout_n=len(motor),
                author_signed_core_v09=core_v09.tolist(),local_signed_core_v10=core_local.tolist(),
                note='Exact author v0.9 signed weights on Table 5 core. The terminal motor projection is evaluated as a nonrecurrent observation layer. This is a restricted reference port, not the full 1024-replicate experiment.')
    simulations={}
    for variant,coreids in [('I2',[0,1,2,3]),('I1',[0,1,2,4])]:
        keep=np.r_[coreids,np.arange(len(CORE),len(rows))]
        signed=np.zeros((len(keep),len(keep)))
        signed[:4]=matrix.loc[rows[coreids],rows[keep]].to_numpy()
        # Author W uses presynaptic signs. Preserve every signed value even if another row type differs.
        signs=np.where((signed<0).any(1),-1.,1.)
        if np.any(signed*signs[:,None]<0):
            raise RuntimeError('Mixed signs in one measured author row')
        for amplitude in (250.,500.):
            rates,*_=rate_port(abs(signed),signs,size[keep],[0],amplitude,True)
            k=f'{variant}_{int(amplitude)}'
            keep_time=(T_AXIS>=.6)&(T_AXIS<1.9)
            src=rates[keep_time]
            pool=src[:,4:].sum(1)
            pooled_score,freq=score(pool,.001)
            active=(src[:,4:].mean(0)>=1)
            mean_score=float(np.mean([score(x,.001)[0] for x in src[:,4:][:,active].T])) if np.any(active) else 0.
            simulations[k]=dict(score=pooled_score,frequency_hz=freq,active_motors=int(active.sum()),
                                active_motor_mean_score=mean_score,role_phase_degrees=phase(src[:,1:4],.001,freq),
                                core_means_hz=src[:,:4].mean(0).tolist(),recovery_max_hz=float(rates[T_AXIS>=2.2].max()))
            np.savez_compressed(out/f'{k}.npz',rate_hz=rates,body_id=rows[keep],t_sec=T_AXIS,signed_weight=signed)
    result['simulations']=simulations
    save(out/'author_local.json',result)
    print('author v0.9 core',core_v09.tolist(),'local v1.0',core_local.tolist(),simulations,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path);p.add_argument('external',type=Path);p.add_argument('mapped',type=Path)
    a=p.parse_args()
    main(a.out,a.external,a.mapped)
