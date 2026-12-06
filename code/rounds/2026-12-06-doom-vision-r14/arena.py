"""Static, non-combat ViZDoom arenas and audited panoramic RGB observations."""
from __future__ import annotations
from dataclasses import dataclass
import io
import math
import os
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import vizdoom as vzd


def wrap(deg):
    return (deg+180)%360-180


# Engine facts measured on ViZDoom 1.3.0 / freedoom2:
#  - new episodes require warmup; afterwards 1-tic pulses are usable
#  - turn rate is ~1 deg per button unit per tic, with signed calibration
#  - pitch is clamped to roughly -32 (up) .. +56 (down)
#  - forward at button 20 covers ~20 units per tic after a ~4 tic ramp
TICS = 3
MIN_DELTA = 6.0
STRICT_COVERAGE = os.environ.get('R14_STRICT_COVERAGE','0')=='1'
FOV = float(os.environ.get('R14_FOV','120'))
NEUTRAL_RGB = 96/255
INTERFACE_VERSION = 'r15-proportional-mask-fov'


def angular_pulse(error,rate,limit):
    """Convert world angle error to an engine pulse, retaining rate polarity.

    Use 1 tic for small corrections after warmup instead of imposing a 3-tic
    minimum, which could cause a large overshoot even with the corrected sign.
    """
    if not np.isfinite(rate) or abs(rate)<.05:
        raise ValueError('Uncalibrated angular rate')
    value=error/(rate*TICS)
    tics=1 if abs(value)<MIN_DELTA else TICS
    value=float(np.clip(error/(rate*tics),-limit,limit))
    # Keep the sign of the converted value, NOT the sign of the world error.
    if abs(value)<1:value=float(np.copysign(1.,value))
    return value,tics


@dataclass(frozen=True)
class Layout:
    name: str
    seed: int
    goal_y: int
    start_y: int=0
    start_yaw: int=0
    obstacle_y: int|None=None
    target: bool=True


def pack(entries,path):
    stream=io.BytesIO(); stream.write(b'\0'*12); index=[]
    for name,data in entries:
        index.append((stream.tell(),len(data),name.encode()));stream.write(data)
    directory=stream.tell()
    for offset,size,name in index:
        stream.write(struct.pack('<ii8s',offset,size,name))
    stream.seek(0);stream.write(struct.pack('<4sii',b'PWAD',len(entries),directory))
    path.write_bytes(stream.getvalue())


def texture(color):
    buf=io.BytesIO();Image.new('RGB',(64,64),color).save(buf,format='PNG');return buf.getvalue()


def make_map(layout,where):
    where.mkdir(parents=True,exist_ok=True)
    path=where/(layout.name+'.wad')
    # The bright green goal is a wall panel, not an actor or a monster.
    g=layout.goal_y
    points=[(-64,-256),(-64,256),(384,256),(384,g+28),(384,g-28),(384,-256)]
    lines=['namespace="ZDoom";'];vertex=0;side=0
    def polygon(points,materials,two_sided=False):
        nonlocal vertex,side
        for x,y in points: lines.append(f'vertex {{x={x}.0; y={y}.0;}}')
        for i,mat in enumerate(materials):
            fields=f'v1={vertex+i}; v2={vertex+(i+1)%len(points)}; sidefront={side}; blocking=true;'
            lines.append(f'sidedef {{sector=0; texturemiddle="{mat}";}}');side+=1
            if two_sided:
                fields+=f' sideback={side}; twosided=true;'
                lines.append(f'sidedef {{sector=0; texturemiddle="{mat}";}}');side+=1
            lines.append('linedef {'+fields+'}')
        vertex+=len(points)
    polygon(points,['R14WALL','R14WALL','R14WALL','R14GOAL' if layout.target else 'R14WALL','R14WALL','R14WALL'])
    if layout.obstacle_y is not None:
        y=layout.obstacle_y
        polygon([(140,y-38),(140,y+38),(164,y+38),(164,y-38)],['R14BLOCK']*4,True)
    lines.extend(['sector {heightfloor=0; heightceiling=128; texturefloor="R14BASE"; textureceiling="R14BASE"; lightlevel=255;}',
        f'thing {{x=48.0; y={layout.start_y}.0; angle={layout.start_yaw%360}; type=1; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}}'])
    pack([('MAP01',b''),('TEXTMAP','\n'.join(lines).encode()),('ENDMAP',b''),('TX_START',b''),
          ('R14WALL',texture((96,96,96))),('R14BASE',texture((96,96,96))),
          ('R14GOAL',texture((45,240,95))),('R14BLOCK',texture((210,48,55))),('TX_END',b'')],path)
    return path


class Arena:
    def __init__(self,layout,where):
        self.layout=layout;self.where=where
        wad=make_map(layout,where)
        game=self.game=vzd.DoomGame()
        game.set_seed(layout.seed);game.set_doom_game_path(str(Path(vzd.__file__).parent/'freedoom2.wad'))
        game.set_doom_scenario_path(str(wad.resolve()));game.set_doom_map('map01')
        game.set_doom_config_path(str((where/(layout.name+'.ini')).resolve()))
        game.set_window_visible(False);game.set_sound_enabled(False);game.set_render_hud(False);game.set_render_weapon(False)
        game.set_screen_format(vzd.ScreenFormat.RGB24);game.set_screen_resolution(vzd.ScreenResolution.RES_320X240)
        game.set_mode(vzd.Mode.PLAYER);game.set_episode_timeout(0)
        game.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA,vzd.Button.LOOK_UP_DOWN_DELTA,vzd.Button.MOVE_FORWARD_BACKWARD_DELTA])
        game.set_button_max_value(vzd.Button.TURN_LEFT_RIGHT_DELTA,180)
        game.set_button_max_value(vzd.Button.LOOK_UP_DOWN_DELTA,90)
        game.set_button_max_value(vzd.Button.MOVE_FORWARD_BACKWARD_DELTA,20)
        game.add_game_args('+freelook 1')
        try:
            game.init()
        except UnicodeDecodeError as error:
            raise RuntimeError(error.object.decode('gb18030',errors='replace')) from error
        game.new_episode();self.warmup();self.settle()
        # ZDoom interpolates the fov cvar over several tics, so a single tic
        # right after the command still reports an intermediate value.
        game.send_game_command(f'fov {FOV:g}')
        for _ in range(40):
            self._pulse(tics=1)
            self.actual_fov=float(self.camera()[5])
            if abs(self.actual_fov-FOV)<1.:
                break
        if abs(self.actual_fov-FOV)>1.:
            game.close()
            raise RuntimeError(f'FOV request {FOV:g} not applied; measured {self.actual_fov:g}')
        self.calibrate()

    def value(self,k): return float(self.game.get_game_variable(getattr(vzd.GameVariable,k)))
    def pose(self): return np.array([self.value(k) for k in ('POSITION_X','POSITION_Y','ANGLE','PITCH')])
    def camera(self): return np.array([self.value(k) for k in ('CAMERA_POSITION_X','CAMERA_POSITION_Y','CAMERA_POSITION_Z','CAMERA_ANGLE','CAMERA_PITCH','CAMERA_FOV')])
    def frame(self): return self.game.get_state().screen_buffer.copy()
    def settle(self):
        # Static world; camera sweeps never include a translation command. Let
        # inertial motion decay before the first observation of an action step.
        for _ in range(45):
            self.game.make_action([0,0,0],1)
            if np.hypot(self.value('VELOCITY_X'),self.value('VELOCITY_Y'))<.002:
                return
        raise RuntimeError('Player did not settle')

    def _pulse(self,turn=0.,pitch=0.,forward=0.,tics=TICS):
        self.game.make_action([float(turn),float(pitch),float(forward)],tics)

    def turn_to(self,target,tol=1.2,tries=14):
        """Closed-loop yaw with signed rate and fine 1-tic corrections."""
        for _ in range(tries):
            error=wrap(target-self.value('ANGLE'))
            if abs(error)<=tol:return error
            value,tics=angular_pulse(error,self.yaw_rate,120)
            before=self.value('ANGLE');self._pulse(turn=value,tics=tics)
            moved=wrap(self.value('ANGLE')-before)
            if abs(value)>1e-6 and abs(moved)>1e-6:
                rate=moved/(value*tics)
                if abs(rate)>.05 and rate*self.yaw_rate>0:self.yaw_rate=rate
        return wrap(target-self.value('ANGLE'))

    def pitch_to(self,target,tol=1.2,tries=14):
        target=float(np.clip(target,-31.,55.))
        for _ in range(tries):
            error=target-self.value('PITCH')
            if abs(error)<=tol:return error
            value,tics=angular_pulse(error,self.pitch_rate,60)
            before=self.value('PITCH');self._pulse(pitch=value,tics=tics)
            moved=self.value('PITCH')-before
            if abs(value)>1e-6 and abs(moved)>1e-6:
                rate=moved/(value*tics)
                if abs(rate)>.05 and rate*self.pitch_rate>0:self.pitch_rate=rate
        return target-self.value('PITCH')

    def forward_to(self,distance):
        """Proportional forward pulses, measuring displacement after settling.

        A positive request must not be converted into a fixed maximum 3-tic
        pulse. The 6.2 gain is an initial estimate; remeasure each settled
        increment and do not continue moving after the requested distance.
        """
        distance=float(np.clip(distance,0.,40.))
        self.last_forward_pulses=[]
        self.settle()
        if distance<=.2:return 0.
        start=self.pose();heading=np.deg2rad(start[2]);axis=np.array([np.cos(heading),np.sin(heading)])
        tolerance=max(.2,.05*distance)
        moved=0.;gain=6.2;stalled=0
        # v=20 for 1 tic moved 6.1 units in the engine audit. Cap the first
        # estimate at ~3 button units per desired unit; subsequent pulses use
        # measured settled displacement and can raise the gain for tiny moves.
        response_bound=.34
        for _ in range(12):
            remaining=distance-moved
            if remaining<=tolerance:break
            # Warmed engine supports 1 tic. Small residuals get small commands;
            # no artificial minimum-distance jump or unbounded retries.
            value=float(np.clip(min(gain*remaining,remaining/response_bound),1.,20.))
            before=self.pose()
            self._pulse(forward=value,tics=1)
            self.settle()
            after=self.pose();delta=float((after[:2]-before[:2])@axis)
            moved=float((after[:2]-start[:2])@axis)
            self.last_forward_pulses.append(dict(value=value,tics=1,requested_remaining=remaining,settled_delta=delta))
            if delta<.015:
                stalled+=1
                if stalled>=2:break
            else:
                stalled=0
                # Conservative upper bound from the actual settled response.
                # Never increase the maximum allowed jump from one noisy pulse.
                response_bound=max(response_bound,1.1*delta/value)
                if delta>remaining:gain=min(gain,.8*value/delta)
        return float(max(0.,moved))

    def warmup(self,tics=30):
        """The engine swallows actions while the level is still starting up."""
        for _ in range(tics):
            self.game.make_action([0,0,0],1)

    def calibrate(self):
        before=self.pose()
        base=self.value('ANGLE')
        yaw_change=0.
        for _ in range(3):
            start=self.value('ANGLE');self._pulse(turn=20.)
            yaw_change=float(wrap(self.value('ANGLE')-start))
            if abs(yaw_change)>=1:break
        if abs(yaw_change)<1: raise RuntimeError('Yaw calibration did not move')
        self.yaw_rate=yaw_change/(20.*TICS)
        self.turn_to(base,tol=.6)
        pitch_change=0.
        for _ in range(3):
            pitch_start=self.value('PITCH');self._pulse(pitch=20.)
            pitch_change=float(self.value('PITCH')-pitch_start)
            if abs(pitch_change)>=1:break
        if abs(pitch_change)<1: raise RuntimeError('Pitch calibration did not move')
        self.pitch_rate=pitch_change/(20.*TICS)
        # Positive pitch button moves the camera down, so geometric up is -PITCH.
        self.camera_pitch_sign=float(-np.sign(pitch_change))
        self.pitch_to(0.,tol=.6)
        self.settle()
        after=self.pose()
        if np.linalg.norm(after[:2]-before[:2])>.1 or abs(wrap(after[2]-before[2]))>.8 or abs(after[3]-before[3])>.8:
            raise RuntimeError('Camera calibration changed the start pose')

    def act(self,action):
        # The controller was trained on a 15 deg / 19 unit step scale.
        target=self.value('ANGLE')+float(np.clip(action[0],-1,1))*15.
        yaw_error=self.turn_to(target,tol=1.2)
        requested=float(np.clip(action[1],0,1))*19.
        moved=self.forward_to(requested)
        self.settle()
        self.last_act=dict(requested_distance=requested,settled_forward=moved,yaw_error=float(yaw_error),pulses=self.last_forward_pulses)

    def close(self): self.game.close()


def project_views(directions,views,base_yaw):
    """Sample RGB for each eye ray from the most central valid camera projection."""
    best=np.full(len(directions),-np.inf);rgb=np.full((len(directions),3),NEUTRAL_RGB,np.float32)
    for frame,cam in views:
        yaw=np.deg2rad(wrap(cam[3]-base_yaw)); pitch=np.deg2rad(cam[4])
        # Camera pitch sign is checked with observed rays in the calibration.
        f=np.array([np.cos(pitch)*np.cos(yaw),np.cos(pitch)*np.sin(yaw),np.sin(pitch)])
        left=np.array([-np.sin(yaw),np.cos(yaw),0.]);up=np.cross(f,left)
        zz=directions@f; h,w=frame.shape[:2];focal=(w/2)/np.tan(np.deg2rad(cam[5]/2))
        x=(w-1)/2-focal*(directions@left)/np.maximum(zz,1e-9)
        y=(h-1)/2-focal*(directions@up)/np.maximum(zz,1e-9)
        take=(zz>0)&(x>=0)&(x<=w-1)&(y>=0)&(y<=h-1)&(zz>best)
        u,v=x[take],y[take];i,j=u.astype(int),v.astype(int);a,b=u-i,v-j
        i1,j1=np.minimum(i+1,w-1),np.minimum(j+1,h-1)
        rgb[take]=((1-a[:,None])*(1-b[:,None])*frame[j,i]+a[:,None]*(1-b[:,None])*frame[j,i1]+(1-a[:,None])*b[:,None]*frame[j1,i]+a[:,None]*b[:,None]*frame[j1,i1])/255.
        best[take]=zz[take]
    return rgb,np.isfinite(best)


def sweep(arena,directions):
    """Sweep static scene using only turn/pitch, restore original pose, audit.

    The scan advances game time, so only static, non-combat maps are supported.
    No position or camera angle is supplied to the controller, only sampled RGB.

    ViZDoom clamps pitch to about -32 (up) .. +56 (down); the three levels below
    are the furthest reachable rows, not the +-55 rows of the synthetic model.
    """
    original=arena.pose();camera0=arena.camera();views=[]
    for pitch in (0.,-30.,50.):
        arena.pitch_to(pitch,tol=.8)
        for offset in (0,60,120,180,240,300):
            arena.turn_to(original[2]+offset,tol=.8)
            cam=arena.camera();cam[4]*=arena.camera_pitch_sign
            views.append((arena.frame(),cam))
    arena.turn_to(original[2],tol=.8);arena.pitch_to(original[3],tol=.8)
    # 引擎俯仰只能按 3 tic 脉冲调节，残差可达 1 度级，恢复后再补一次
    arena.turn_to(original[2],tol=.8);arena.pitch_to(original[3],tol=.8)
    final=arena.pose()
    drift=max(float(np.linalg.norm(final[:2]-original[:2])),max(float(np.linalg.norm(c[:3]-camera0[:3])) for _,c in views))
    if drift>1.5 or abs(wrap(final[2]-original[2]))>1.5 or abs(final[3]-original[3])>2.5:
        raise RuntimeError(f'Panorama scan changed pose: {original} -> {final}, drift={drift}')
    columns,covered=project_views(directions,views,original[2])
    stats=dict(covered=int(covered.sum()),columns=len(covered),missing=int((~covered).sum()),
               max_position_drift=drift,yaw_error=float(wrap(final[2]-original[2])),
               pitch_error=float(final[3]-original[3]),
               visible_mask=covered.tolist(),
               measured_fov=float(camera0[5]),interface_version=INTERFACE_VERSION,
               camera_angles=[c[3:].tolist() for _,c in views])
    if STRICT_COVERAGE and not covered.all():
        raise RuntimeError(f'Incomplete panorama: {covered.sum()}/{len(covered)} eyes; no border duplication')
    return columns,stats




