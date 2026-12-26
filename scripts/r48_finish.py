"""Resume R48 from atomic cached batches. Fail closed on any upstream error."""
from pathlib import Path
import subprocess,sys
f=Path('runs/r48')
for stage,done in [('jac','batch/dev4.npz'),('screen','screen.json'),('train','done.json'),('report','analysis.json'),('check','replay.json')]:
    if (f/done).exists():continue
    subprocess.run([sys.executable,'-B','-u',str(Path(__file__).with_name('r48_'+stage+'.py'))],check=True)
    assert (f/done).exists()
