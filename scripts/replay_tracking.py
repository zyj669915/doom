"""Reuse a game trajectory only when all controller outputs match on every input."""
import argparse
import shutil
from pathlib import Path
from tracker import Tracker,StaticRecognizer,VISION,scores,read_json,load_npz,save_json
from verify_tracking import digest,suite


class RecordedSensor:
    def __init__(self):
        self.eye=StaticRecognizer(VISION)
        self.motor=self

    def reset(self):
        pass

    def read(self,frame):
        return scores(frame,self.eye.m),self.raw


def replay(source,dest):
    sensor=RecordedSensor()
    for name in suite():
        old=source/name
        new=dest/name
        if not (old/'report.json').exists() or new.exists():
            continue
        doc=read_json(old/'report.json')
        if not doc['summary']['passed']:
            print('rerun',name)
            continue
        frames=load_npz(old/'frames.npz')['frames']
        ctrl=Tracker(sensor,doc['policy'])
        dyaw=0.
        for frame,row in zip(frames[:-1],doc['rows'],strict=True):
            sensor.raw=row['decision']['motor']
            d=ctrl.step(frame,dyaw)
            if d!=row['decision']:
                print('rerun',name,[k for k in d if d[k]!=row['decision'][k]])
                break
            dyaw=row['dyaw']
        else:
            new.mkdir(parents=True)
            for f in ['frames.npz','frames.sha256.json','report.json']:
                shutil.copyfile(old/f,new/f)
            save_json(new/'replay.json',dict(source=str(old),report=digest(old/'report.json'),
                      steps=len(doc['rows']),recorded='R27 motor, RGB, yaw delta',identical=True))
            print('identical',name)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('dest',type=Path)
    args=parser.parse_args()
    replay(args.source,args.dest)
