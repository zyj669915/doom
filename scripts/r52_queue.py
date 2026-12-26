"""Run sequentially. Initial invocation waits for the separately started white pilot."""
import sys,subprocess,time,os,datetime
from pathlib import Path
d=Path('runs/r52')
def report():
    subprocess.run([sys.executable,'-B','scripts/r52_report.py'],check=True)
def run(task,kind):
    with (d/(kind+'_'+task+'.log')).open('a') as f:
        proc=subprocess.Popen([sys.executable,'-u','-B','scripts/r52_'+task+'.py',kind],stdout=f,stderr=subprocess.STDOUT)
        print(kind,task,proc.pid,datetime.datetime.now(),flush=True)
        while proc.poll() is None:
            time.sleep(20);report()
        if proc.returncode:raise RuntimeError((kind,task,proc.returncode))
lock=d/'queue.pid'
with lock.open('x') as f:f.write(str(os.getpid()))
try:
    if '--wait-white' in sys.argv:
        for _ in range(150):
            report()
            if (d/'white/done.txt').exists():break
            time.sleep(20)
        else:raise RuntimeError('check white logs before resume')
    for kind in ['white','dark','bar']:
        if (d/kind/'done.txt').exists():continue
        if not (d/kind/'b7.npz').exists():run('data',kind)
        run('fit',kind)
    report();print('finished',datetime.datetime.now(),flush=True)
finally:lock.unlink()
