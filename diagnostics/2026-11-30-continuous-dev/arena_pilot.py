"""An original high-contrast static target room for the ViZDoom Level 1 pilot."""
import io
import math
from pathlib import Path
import struct

import numpy as np
from PIL import Image
import vizdoom as vzd

import game_pilot as pilot
from shared import arm, sha


def pack_wad(path, target_y):
    """Minimal original UDMF room, with generated uniform wall textures."""
    points=[(0,-256),(0,256),(384,256),(384,target_y+34),(384,target_y-34),(384,-256)]
    text=['namespace="ZDoom";']
    for x,y in points:
        text.append(f"vertex {{x={x}.0; y={y}.0;}}")
    for i in range(len(points)):
        text.append(f"linedef {{v1={i}; v2={(i+1)%len(points)}; sidefront={i}; blocking=true;}}")
        tex="MLAMP" if i==3 else "MDARK"
        text.append(f'sidedef {{sector=0; texturemiddle="{tex}";}}')
    text+=['sector {heightfloor=0; heightceiling=128; texturefloor="MDARK"; textureceiling="MDARK"; lightlevel=255;}',
           'thing {x=48.0; y=0.0; angle=0; type=1; skill1=true; skill2=true; skill3=true; skill4=true; skill5=true; single=true;}']
    def tex(value):
        buf=io.BytesIO()
        Image.new("RGB",(64,64),(value,value,value)).save(buf,format="PNG")
        return buf.getvalue()
    entries=[("MAP01",b""),("TEXTMAP","\n".join(text).encode()),("ENDMAP",b""),
             ("TX_START",b""),("MLAMP",tex(246)),("MDARK",tex(14)),("TX_END",b"")]
    stream=io.BytesIO()
    stream.write(b"\0"*12)
    index=[]
    for name, data in entries:
        index.append((stream.tell(),len(data),name.encode()))
        stream.write(data)
    directory=stream.tell()
    for offset,n,name in index:
        stream.write(struct.pack("<ii8s",offset,n,name))
    stream.seek(0)
    stream.write(struct.pack("<4sii",b"PWAD",len(entries),directory))
    with path.open("xb") as f:
        f.write(stream.getvalue())


class PanelNative:
    def __init__(self,seed,target_y,start_time=1):
        self.game=vzd.DoomGame()
        path=(Path.cwd()/("right_panel.wad" if target_y<0 else "left_panel.wad")).resolve()
        iwad=(Path(vzd.__file__).parent/"freedoom2.wad").resolve()
        self.assets={"kind":"original static panel room","wad_sha256":sha(path),"iwad_sha256":sha(iwad),
                     "target_x":384,"target_y":target_y,"vizdoom_version":vzd.__version__}
        self.game.set_seed(seed)
        self.game.set_doom_game_path(str(iwad))
        self.game.set_doom_scenario_path(str(path))
        self.game.set_doom_map("map01")
        self.game.set_window_visible(False)
        self.game.set_sound_enabled(False)
        self.game.set_render_hud(False)
        self.game.set_render_weapon(False)
        self.game.set_screen_format(vzd.ScreenFormat.RGB24)
        self.game.set_screen_resolution(vzd.ScreenResolution.RES_640X480)
        self.game.set_episode_timeout(100)
        self.game.set_episode_start_time(start_time)
        self.game.set_mode(vzd.Mode.PLAYER)
        self.game.set_available_buttons([vzd.Button.TURN_LEFT_RIGHT_DELTA])
        self.game.set_button_max_value(vzd.Button.TURN_LEFT_RIGHT_DELTA,6)
        self.game.init()
        self.game.new_episode()

    def act(self,action):
        self.game.make_action([action["turn"]],1)

    def pixels(self):
        return self.game.get_state().screen_buffer.copy()

    def close(self):
        self.game.close()


class PanelEnvironment(pilot.TurnEnvironment):
    def reset(self):
        self.close()
        self.target_y=-112 if self.seed==41047 else 112
        self.native=PanelNative(self.seed,self.target_y)
        self.ticks=0
        self.settled=0
        self.done=False
        frame=self.native.pixels()
        if frame.shape!=(480,640,3) or frame.max()<100 or frame.min()>50:
            raise RuntimeError("invalid screen shape or insufficient initial rendered panel contrast")
        return frame

    def telemetry(self):
        g=self.native.game
        if g.is_episode_finished():
            return None
        x,y,yaw=(float(g.get_game_variable(k)) for k in (vzd.GameVariable.POSITION_X,vzd.GameVariable.POSITION_Y,
                                                        vzd.GameVariable.ANGLE))
        bearing=math.degrees(math.atan2(self.target_y-y,384-x))
        return {"target_id":0,"target_type":"StaticWallPanel","target_x":384,"target_y":self.target_y,
                "player_x":x,"player_y":y,"heading_deg":yaw,"bearing_error_deg":(bearing-yaw+180)%360-180}


def run(out,check):
    pack_wad(out/"left_panel.wad",112)
    pack_wad(out/"right_panel.wad",-112)
    pilot.TurnEnvironment=PanelEnvironment
    pilot.SPLITS=pilot.SPLITS | {"validation":(41047,41057)}
    pilot.run(out,check)

