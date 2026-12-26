"""Corrected T06/T09/T10: one production adapter, fresh matched scene per arm.

No learned readout; game-fire event checked only in the static test map, no
monsters or combat behavior. Fail closed on engine initialization errors.
"""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import NamedRuntime,ColourConnectome
from arena import Arena,Layout,sweep,wrap


def pose_delta(before,after):return dict(dx=float(np.linalg.norm(after[:2]-before[:2])),dyaw=float(wrap(after[2]-before[2])))


def visible_vizdoom_processes():
    """Read-only Windows preflight; no killing, no interference with other runs."""
    if os.name!='nt':raise RuntimeError('Windows process preflight requires PowerShell')
    # This uses the same process inventory as the user's manual preflight.
    # Unlike tasklist, it does not require querying process command lines.
    script="[Console]::OutputEncoding=[Text.Encoding]::UTF8; ConvertTo-Json -Compress -InputObject @(Get-Process -ErrorAction Stop | Where-Object ProcessName -eq 'vizdoom' | Select-Object Id,ProcessName)"
    p=subprocess.run(['powershell.exe','-NoProfile','-NonInteractive','-Command',script],capture_output=True,check=False)
    if p.returncode:raise RuntimeError('Cannot verify that ViZDoom is idle; stop before creating an instance')
    rows=json.loads(p.stdout.decode('utf-8-sig'))
    return [dict(name=r['ProcessName'],pid=r['Id']) for r in rows]


def await_closed_engine(timeout=6.):
    deadline=time.monotonic()+timeout
    while True:
        active=visible_vizdoom_processes()
        if not active:return
        if time.monotonic()>=deadline:raise RuntimeError(f'Previous engine or another run still visible: {active}')
        time.sleep(.25)


def run(output,steps=20,visual_model='original'):
    output.mkdir(parents=True,exist_ok=False);report=dict(status='RUNNING',training_steps=0,visual_model=visual_model,adapter={},loops={})
    # An exclusive project-local lock prevents overlapping R17 closed-loop runs.
    # Stale lock files are left untouched unless owned by this invocation.
    lock=HERE/'r17_vizdoom_run.lock';owned=False
    try:
        with lock.open('x',encoding='utf-8') as f:
            owned=True;f.write(str(os.getpid()))
        report['visible_vizdoom_before']=visible_vizdoom_processes()
        if report['visible_vizdoom_before']:
            raise RuntimeError('A ViZDoom process is already visible; wait for its owner to finish')
        # Direct instrument test through production act, no neural input.
        a=Arena(Layout('r17_adapter',1234,0,target=False),output/'maps',enable_attack=True)
        try:
            for tag,cmd in [('zero',[0,0,0]),('small_left',[.054,0,0]),('small_right',[-.054,0,0]),('forward',[0,.056,0]),('back',[0,-.056,0]),('event',[0,0,1])]:
                p=a.pose();ammo0=a.value('AMMO2');a.act(cmd);q=a.pose();ammo1=a.value('AMMO2')
                report['adapter'][tag]=dict(command=cmd,**pose_delta(p,q),signed_along=float((q[:2]-p[:2])@np.array([np.cos(np.deg2rad(p[2])),np.sin(np.deg2rad(p[2]))])),ammo_before=ammo0,ammo_after=ammo1,act=a.last_act)
        finally:a.close()
        await_closed_engine()
        net=ColourConnectome()
        if visual_model=='graded-t4t5':
            from hybrid_runtime import GradedT4T5Runtime
            runtime_type=GradedT4T5Runtime
        else:runtime_type=NamedRuntime
        # Each arm starts from the identical new scene; no-target is a distinct
        # negative case, not the positive closed-loop test.
        for mode in ('biological','bci'):
            report['loops'][mode]={};runtime=runtime_type(net,mode)
            for name,y,target,condition in [('left',100,True,'normal'),('right',-100,True,'normal'),('blank',100,True,'blank'),('no_edges',100,True,'no_edges'),('action_disabled',100,True,'action_disabled'),('frozen_input',100,True,'frozen_input'),('no_target',0,False,'normal')]:
                runtime.reset();a=Arena(Layout(f'{mode}_{name}',1235,y,target=target),output/'maps',enable_attack=True);rows=[];first=None
                initial=a.pose()
                try:
                    for t in range(steps):
                        rgb,stats=sweep(a,net.directions);mask=np.asarray(stats['visible_mask'],bool)
                        if first is None:first=(rgb.copy(),mask.copy())
                        if condition=='frozen_input':rgb,mask=first
                        command=runtime.step(rgb,mask,connected=condition!='no_edges',blank=condition=='blank');u=runtime.action(command)
                        submitted=np.zeros(3) if condition=='action_disabled' else u
                        before=a.pose();a.act(submitted);after=a.pose()
                        rows.append(dict(t=t+1,command=u.tolist(),submitted=submitted.tolist(),raw=command['raw'],**pose_delta(before,after),pose=after.tolist(),coverage=stats['covered']))
                finally:a.close()
                await_closed_engine()
                report['loops'][mode][name]=dict(steps=len(rows),initial_pose=initial.tolist(),total_motion=sum(r['dx'] for r in rows),total_yaw=sum(r['dyaw'] for r in rows),rows=rows)
                (output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        report['status']='COMPLETE'
    except Exception as e:
        report['status']='BLOCKED_OR_FAILED';report['error']=str(e);report['failure_cause']='not established';raise
    finally:
        try:
            report['visible_vizdoom_after']=visible_vizdoom_processes()
        except Exception as e:report['after_process_check_error']=str(e)
        try:(output/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        finally:
            if owned:lock.unlink()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--steps',type=int,default=20);p.add_argument('--visual-model',choices=('original','graded-t4t5'),default='original');a=p.parse_args();run(a.output,a.steps,a.visual_model)
