"""Original R7 arenas and native ViZDoom observation/reward plumbing."""
import concurrent.futures
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing
from pathlib import Path
import subprocess

import numpy as np

from settings import ACC, P
from game import pack, texture

COMBAT = ("static", "moving", "distance", "multiple", "active", "spawn")
TRACKING = ("occlusion", "distractor", "similar", "contrast", "reverse")
NAVIGATION = ("barrier", "corridor")
NATIVE = ("native_basic", "native_defend")


@dataclass(frozen=True)
class Case:
    name: str
    kind: str
    seed: int
    angle: float
    depth: int
    width: int
    shade: int
    background: int
    x: int
    y: int
    yaw: int
    offset: int

    @property
    def enemies(self):
        return 3 if self.kind == "multiple" else 1

    @property
    def track(self):
        return self.kind in TRACKING

    @property
    def walls(self):
        if self.kind == "barrier":
            return [(155, 173, self.y-46+self.offset, self.y+46+self.offset)]
        if self.kind == "corridor":
            return [(148, 172, -240, 20+self.offset), (238, 252, 104+self.offset, 280)]
        if self.kind == "occlusion":
            return [(180, 193, -23+self.offset, 23+self.offset)]
        return []


def cases(root_seed, kinds, count, prefix):
    result = []
    for i, kind in enumerate(kinds):
        for j in range(count):
            seed = root_seed + i*100 + j
            rng = np.random.default_rng(seed)
            angle = float(rng.choice([-26, -18, -10, 0, 10, 18, 26]))
            depth = int(rng.choice([230, 294, 355, 420])) if kind in ("distance","spawn") else 350
            width = int(rng.choice([32, 38, 45]))
            background = int(rng.choice([12,32,48,64])) if kind == "contrast" else 16
            shade = int(rng.choice([156,184,223,249])) if kind == "contrast" else 247
            x,y,yaw = (int(rng.integers(39,75)), int(rng.integers(-70,71)),
                       int(rng.choice([-22,-10,0,10,22]))) if kind == "spawn" else (48,0,0)
            offset = int(rng.integers(-12,13))
            if kind in NAVIGATION:
                angle = 0 if kind == "corridor" else float(rng.choice([-6, 0, 6]))
                depth = 352
            if kind in TRACKING:
                angle = float(rng.choice([-10, 0, 10]))
                y = 0
            result.append(Case(f"{prefix}_{kind}_{j:02d}",kind,seed,angle,depth,width,
                               shade,background,x,y,yaw,offset))
    return result


def decorate(target):
    same = '''Radius 14
    Height 58
    Scale 1.55
    Health 20
    RenderStyle Translucent
    Alpha 1.0
    +NOGRAVITY'''
    return (f'''actor R7Hostile 17101 {{
      {same}
      +SOLID +SHOOTABLE +ISMONSTER +COUNTKILL +NOBLOOD
      States {{
        Spawn:
          BRVX A -1 Bright
          Stop
        Death:
          TNT1 A 1
          Stop
      }}
    }}
    actor R7Shooter : R7Hostile 17102 {{
      States {{
        Spawn:
          BRVX A 6 Bright A_Look
          Loop
        See:
          BRVX A 5 Bright A_FaceTarget
          BRVX A 8 Bright A_CustomMissile("DoomImpBall", 22, 0, 0)
          BRVX A 12 Bright
          Loop
      }}
    }}
    actor R7Decoy 17103 {{
      {same}
      +NOINTERACTION
      States {{
        Spawn:
          BRVX A -1 Bright
          Stop
      }}
    }}
    actor R7Goal : R7Decoy 17104 {{}}''').encode()


def make_map(case, where, acc=ACC):
    if case.kind in NATIVE:
        return None
    where.mkdir(parents=True, exist_ok=True)
    wad = where / (case.name + ".wad")
    if wad.exists():
        return wad
    data = ['namespace="ZDoom";']
    vertex, wall, sidedef = 0, 0, 0

    def walls(points, material, two_sided=False):
        nonlocal vertex, wall, sidedef
        for x,y in points:
            data.append(f"vertex {{ x={x}.0; y={y}.0; }}")
        for k in range(len(points)):
            nx = vertex + (k+1) % len(points)
            fields = f" v1={vertex+k}; v2={nx}; blocking=true; sidefront={sidedef}; "
            data.append(f'sidedef {{ sector=0; texturemiddle="{material}"; }}')
            sidedef += 1
            if two_sided:
                fields += f" twosided=true; sideback={sidedef}; "
                data.append(f'sidedef {{ sector=0; texturemiddle="{material}"; }}')
                sidedef += 1
            data.append("linedef {" + fields + "}")
            wall += 1
        vertex += len(points)

    walls([(-64,-332),(-64,332),(520,332),(520,-332)], "R7WALL")
    for x0,x1,y0,y1 in case.walls:
        # Doubled midtextures render from either side and enforce engine collision.
        walls([(x0,y0),(x0,y1),(x1,y1),(x1,y0)], "R7BLOCK", True)
    data += ['sector { heightfloor=0; heightceiling=128; texturefloor="R7BASE"; textureceiling="R7BASE"; lightlevel=255; }']
    data += [f"thing {{ x={case.x}.0; y={case.y}.0; angle={case.yaw % 360}; type=1; "
             "skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true; }"]
    center = round(case.y + (case.depth-case.x)*math.tan(math.radians(case.angle)))
    actor_type=17102 if case.kind=="active" else (17104 if case.kind in NAVIGATION else 17101)
    actors = [(case.depth,center,actor_type)]
    if case.kind=="multiple":
        actors += [(case.depth-35,center-115,17101),(case.depth+35,center+115,17101)]
    if case.kind in ("distractor","similar"):
        actors += [(-12,0,17103)]
    if case.kind == "similar":
        actors.append((-12,0,17103))
    for i,(x,y,actor) in enumerate(actors):
        data.append(f"thing {{ x={x}.0; y={y}.0; height=16.0; angle=180; type={actor}; id={420+i}; "
                    "skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true; }")
    lumps = [("MAP01", b""), ("TEXTMAP","\n".join(data).encode())]
    if case.kind in TRACKING or case.kind=="moving":
        n=150
        frame=np.arange(n)
        drift=1 if case.seed%2 else -1
        asc=(frame-22)*2*drift
        if case.kind=="occlusion":
            pos=(frame-45)*2*drift + 2*case.offset
        elif case.kind=="reverse":
            pos=np.where(frame<38,frame-10,76-frame-10)*2*drift+center
        elif case.kind=="moving":
            pos=center+np.where(frame<68, frame-15,121-frame)*2*drift
        else:
            pos=center+np.clip(frame-16,0,None)*2*drift
        if case.kind in ("distractor","similar"):
            pos=center+np.clip(frame-16,0,None)*drift
        paths=[(np.full(n,case.depth),np.clip(pos,-255,255))]
        for j in range(1,len(actors)):
            sign = (-1 if j==1 else 1)*drift
            dep=np.where(frame<20,-12,case.depth)
            y=center+sign*np.clip(90-(frame-20)*2,-165,190)
            paths.append((dep,y))
        def coords(xs):
            return ", ".join(f"{int(v)}.0" for v in xs)
        source = ['#include "zcommon.acs"']
        if case.kind=="occlusion":
            source.append("global int 1: covered;")
        body = []
        for i,(x,y) in enumerate(paths):
            source += [f"int x{i}[{n}] = {{{coords(x)}}};",f"int y{i}[{n}] = {{{coords(y)}}};"]
            body.append(f"if (GetActorProperty({420+i}, APROP_Health) > 0) "
                        f"SetActorPosition({420+i}, x{i}[t], y{i}[t], 16.0, 0);")
        if case.kind=="occlusion":
            body.extend(["covered = t >= 36 && t < 48;",
                         "SetActorProperty(420, APROP_Alpha, covered ? 0 : 1.0);"])
        source += [f"script 1 OPEN {{ int t; for(t=0;t<{n};t++) {{", *body, "Delay(1); }}"]
        acs = where / (case.name + ".acs")
        out = where / (case.name + ".o")
        acs.write_text("\n".join(source),encoding="utf-8")
        subprocess.run([str(acc), "-i", str(acc.parent), str(acs), str(out)],
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,check=True)
        lumps.append(("BEHAVIOR",out.read_bytes()))
    lumps.extend([("ENDMAP",b""),("DECORATE",decorate(case)),("S_START",b""),
                  ("BRVXA0",texture(case.width,34,case.shade,True)),("S_END",b""),
                  ("TX_START",b""),("R7BASE",texture(64,64,case.background)),
                  ("R7WALL",texture(64,64,case.background+6)),
                  ("R7BLOCK",texture(64,128,203)),("TX_END",b"")])
    pack(lumps,wad)
    return wad


def wrap_angle(angle):
    return (angle + 180) % 360 - 180


class Arena:
    def __init__(self,case,wad,workspace,lane,tracking=False):
        import vizdoom as v
        self.case, self.api = case,v
        self.game=g=v.DoomGame()
        self.tick=0
        self.still=0
        self.label=tracking
        self.victory=False
        self.crossed=False
        home=Path(v.__file__).parent
        if case.kind in NATIVE:
            mode = "basic" if case.kind=="native_basic" else "defend_the_center"
            g.load_config(str(home/"scenarios"/f"{mode}.cfg"))
        else:
            g.set_doom_scenario_path(str(wad.resolve()))
            g.set_doom_map("map01")
            g.set_doom_skill(3)
            g.set_living_reward(-0.001)
            g.set_death_penalty(1)
        g.set_doom_game_path(str(home/"freedoom2.wad"))
        g.set_doom_config_path(str(workspace/f"lane_{lane}.ini"))
        g.set_seed(case.seed)
        g.set_window_visible(False)
        g.set_sound_enabled(False)
        g.set_render_hud(False)
        g.set_render_weapon(False)
        g.set_screen_format(v.ScreenFormat.RGB24)
        g.set_screen_resolution(v.ScreenResolution.RES_640X480)
        g.set_episode_timeout(P["episode_ticks"]+P["opening_ticks"]+4)
        g.set_mode(v.Mode.PLAYER)
        buttons=[v.Button.TURN_LEFT_RIGHT_DELTA,v.Button.MOVE_FORWARD_BACKWARD_DELTA,
                 v.Button.MOVE_LEFT_RIGHT_DELTA,v.Button.ATTACK]
        g.set_available_buttons(buttons)
        for b,limit in zip(buttons,(6,24,24)):
            g.set_button_max_value(b,limit)
        g.set_objects_info_enabled(True)
        g.set_labels_buffer_enabled(tracking)
        try:
            g.init()
            g.new_episode()
            for _ in range(P["opening_ticks"]):
                g.make_action([0.,0.,0.,0.],1)
            self.previous=self.measure()
            self.initial_ammo=self.previous["ammo"]
        except BaseException:
            g.close()
            raise

    def frame(self):
        state=self.game.get_state()
        return state.screen_buffer if state is not None else None

    def measure(self):
        g=self.game
        var=self.api.GameVariable
        names={"x":"POSITION_X","y":"POSITION_Y","yaw":"ANGLE","hp":"HEALTH",
               "ammo":"AMMO2","hits":"HITCOUNT","kills":"KILLCOUNT"}
        vals={name:float(g.get_game_variable(getattr(var,source))) for name,source in names.items()}
        state=g.get_state()
        objects=state.objects if state is not None else []
        target_names={"R7Hostile","R7Shooter","R7Goal"}
        if self.case.kind in NATIVE:
            target_names|={"DoomImp","Cacodemon","Demon","ZombieMan","ShotgunGuy","HellKnight","LostSoul"}
        targets = [o for o in objects if o.name in target_names]
        decoys = [o for o in objects if o.name=="R7Decoy" and o.position_x>0]
        if self.case.kind=="multiple":
            targets.sort(key=lambda o: math.hypot(o.position_x-vals["x"],o.position_y-vals["y"]))
        else:
            targets.sort(key=lambda o:o.id)
        def place(o):
            dx,dy=o.position_x-vals["x"],o.position_y-vals["y"]
            return math.hypot(dx,dy), wrap_angle(math.degrees(math.atan2(dy,dx))-vals["yaw"])
        target=targets[0] if targets else None
        distance,err=place(target) if target else (None,None)
        visible=bool(target is not None and abs(err)<45)
        if self.label and target is not None and state is not None:
            visible=any(entry.object_id==target.id for entry in state.labels)
        covered=(self.case.kind=="occlusion" and g.get_game_variable(var.USER1)>0)
        if covered:
            visible=False
        vals.update(range=distance,error_deg=err,visible=visible,
                    scripted_cover=bool(covered),
                    decoy_error=min([abs(place(o)[1]) for o in decoys],default=None),
                    dead=g.is_player_dead(),engine_done=g.is_episode_finished())
        return vals

    def step(self,action):
        base=self.previous
        if self.case.track:
            action=(action[0],0.,0.,0.)
        native=float(self.game.make_action([float(a) for a in action],1))
        self.tick+=1
        now=self.measure()
        moved=math.hypot(now["x"]-base["x"],now["y"]-base["y"])
        command=abs(action[1])+abs(action[2])
        if self.case.track:
            command=0
        self.still=self.still+1 if command >= 8 and moved<0.11 else 0
        collision=self.still>=3
        if self.case.walls:
            x0,x1,y0,y1 = self.case.walls[0]
            if base["x"]<=x1+17<now["x"] and (now["y"]<y0-13 or now["y"]>y1+13):
                self.crossed=True
        kills=now["kills"]-base["kills"]
        hits=now["hits"]-base["hits"]
        if self.case.track:
            success=False
        elif self.case.kind in NAVIGATION:
            success=self.crossed and now["range"] is not None and now["range"]<=P["avoidance_end_range"] and now["x"]>max(w[1] for w in self.case.walls)+20
        else:
            success=now["kills"]>=self.case.enemies and not now["dead"]
        done=success or now["engine_done"] or self.tick>=P["episode_ticks"]
        # Truth and score stay in this worker. The policy API receives visual observations.
        angle_reward=0.
        approach_reward=0.
        if base["range"] is not None and now["range"] is not None:
            angle_reward=.028*(abs(base["error_deg"])-abs(now["error_deg"]))
            if not self.case.track:
                approach_reward=.009*(base["range"]-now["range"])
        harm=max(0.,base["hp"]-now["hp"])
        shots=max(0.,base["ammo"]-now["ammo"])
        reward=.011 * float(np.clip(native,-10,10))+angle_reward+approach_reward + .35*hits + 3.*kills
        reward += (2.5 if success and self.case.kind in NAVIGATION else 0.)-.02*harm-.025*shots-.09*collision-.009
        if now["dead"]:
            reward-=1.4
        self.previous=now
        sample=now|{"step":self.tick,"native_reward":native,"reward":float(reward),"collision":bool(collision),
                    "shots":int(self.initial_ammo-now["ammo"]),"crossed":bool(self.crossed),
                    "success":bool(success),"done":bool(done)}
        return (None if done else self.frame()),float(reward),bool(done),sample

    def close(self):
        self.game.close()


_games={}


def worker(op,values):
    out=[]
    for lane,payload in values:
        if op in ("open","close"):
            previous=_games.pop(lane,None)
            if previous is not None:
                previous.close()
        if op=="open":
            case,wad,path,track=payload
            arena=Arena(case,wad,path,lane,track)
            _games[lane]=arena
            out.append((lane,arena.frame()))
        elif op=="step":
            out.append((lane,_games[lane].step(payload)))
    return out


class Batch:
    """Each headless process has an isolated game lane and seed."""
    def __init__(self,batch,workers=4):
        context=multiprocessing.get_context("spawn")
        self.executors=[concurrent.futures.ProcessPoolExecutor(max_workers=1,mp_context=context)
                        for _ in range(min(batch,workers))]
        self.lanes=set()

    def call(self,op,items):
        groups=[[] for _ in self.executors]
        if op=="open":
            self.lanes.update(lane for lane,_ in items)
        for lane,arg in items:
            groups[lane%len(groups)].append((lane,arg))
        futures=[pool.submit(worker,op,group) for pool,group in zip(self.executors,groups) if group]
        result=dict(item for job in futures for item in job.result(timeout=45))
        if op=="close":
            self.lanes.difference_update(lane for lane,_ in items)
        return result

    def __enter__(self):
        return self

    def __exit__(self,exc_type,exc,trace):
        try:
            self.call("close",[(lane,None) for lane in sorted(self.lanes)])
        except Exception:
            if exc is None:
                raise
        finally:
            for pool in self.executors:
                pool.shutdown(wait=True,cancel_futures=True)
