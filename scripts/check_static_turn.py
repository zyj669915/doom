"""静态读出管道检查及真实 ViZDoom 定向验收；目标坐标仅进入计分。"""
import argparse
import os
from pathlib import Path
import numpy as np
from probe_visual_target import (ColourConnectome, EXPERIMENTS, arena, read_json, write_json)
from probe_static_position import stimuli, FOV
from static_turn_runtime import StaticTurnRuntime, apply_checkpoint
from r18_acceptance import HERE, new_arena
from closed_loop import await_closed_engine, visible_vizdoom_processes


def error(pose, goal_y):
    return float(arena.wrap(np.degrees(np.arctan2(goal_y-pose[1], 384-pose[0]))-pose[2]))


def run(args):
    net = ColourConnectome()
    if args.checkpoint:
        apply_checkpoint(net, args.checkpoint)
    scale = read_json(EXPERIMENTS/'r20_turn_benchmark.json')['calibrated_turn_scale']
    rt = StaticTurnRuntime(net, scale)
    for left,right,expected in [(scale,0,1),(0,scale,-1),(scale,scale,0)]:
        assert rt.decode_turn(left,right,scale)[0] == expected
    result = dict(status='RUNNING', scale=scale, checkpoint=str(args.checkpoint), trials=[])
    if not args.game:
        for case,frame in stimuli():
            if case['background'] != 'flat' or case['angle'] not in (-20,20):
                continue
            rt.reset()
            rgb,mask = arena.project_views(net.directions,[(frame,np.array([0,0,0,0,0,FOV]))],0)
            rows=[]
            for _ in range(args.steps):
                cmd=rt.step(rgb,mask)
                rows.append(dict(turn=cmd['turn'], diagnostics=cmd['turn_diagnostics']))
            # 管道接通不等于方向已经学对；不得用刺激标签改输出符号。
            assert any(abs(row['turn']) > 0 for row in rows)
            result['trials'].append(dict(case=case, rows=rows))
            write_json(args.output/'report.json',result)
    else:
        lock=HERE/'r17_vizdoom_run.lock'
        owned=False
        try:
            with lock.open('x',encoding='utf-8') as f:
                owned=True
                f.write(str(os.getpid()))
            if visible_vizdoom_processes():
                raise RuntimeError('已有 ViZDoom 进程，不启动并发引擎')
            for angle in (-12,12,0):
                layout=arena.Layout(f'static_{angle}',2424,0,start_yaw=-angle)
                a=new_arena(layout,args.output/f'map_{angle}')
                rt.reset()
                rows=[]
                try:
                    initial=error(a.pose(),layout.goal_y)
                    for i in range(args.steps):
                        rgb,stats=arena.sweep(a,net.directions)
                        cmd=rt.step(rgb,np.asarray(stats['visible_mask'],bool))
                        before=a.pose()
                        # 只验收定向：前进与开火禁用，避免距离变化混淆角度。
                        a.act(np.array([cmd['turn'],0],dtype=float))
                        after=a.pose()
                        rows.append(dict(step=i,error_before=error(before,layout.goal_y),
                                         error_after=error(after,layout.goal_y),turn=cmd['turn'],
                                         dyaw=float(arena.wrap(after[2]-before[2]))))
                finally:
                    a.close()
                    await_closed_engine()
                tail=[abs(r['error_after']) for r in rows[-5:]]
                result['trials'].append(dict(initial_error=initial,rows=rows,
                    final_error=rows[-1]['error_after'],
                    held_within_2_degrees=len(tail)==5 and max(tail)<=2))
                write_json(args.output/'report.json',result)
        finally:
            if owned:
                lock.unlink()
    result['status']='COMPLETE'
    result['scope']='真实渲染绿色墙板定向，不是敌人识别；合成方块训练的跨外观验证' if args.game else '管道非零与固定符号检查，不是行为学会'
    write_json(args.output/'report.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--game',action='store_true')
    args=p.parse_args()
    if args.steps<1:
        p.error('步数必须为正')
    args.output.mkdir(parents=True,exist_ok=False)
    try:
        run(args)
    except Exception as exc:
        write_json(args.output/'report.json',dict(status='FAILED',error=str(exc)))
        raise
