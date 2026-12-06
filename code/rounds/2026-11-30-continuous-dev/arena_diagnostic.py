"""Localize the original room's action-smoke failure on a developer seed."""
import vizdoom as vzd
from arena_pilot import PanelNative, pack_wad
from shared import write_json


def run(out, check):
    pack_wad(out/"left_panel.wad",112)
    result={}
    for start in (1,14):
        check()
        p=PanelNative(40991,112,start_time=start)
        rows=[]
        try:
            for commanded in (0,6,6,6,0,-6,-6,-6):
                before = float(p.game.get_game_variable(vzd.GameVariable.ANGLE))
                p.act({"turn":commanded})
                after = float(p.game.get_game_variable(vzd.GameVariable.ANGLE))
                rows.append({"tick":int(p.game.get_episode_time()),"command":commanded,
                             "applied":p.game.get_last_action(),"angle_before":before,"angle_after":after,
                             "delta":(after-before+180)%360-180})
        finally:
            p.close()
        result[str(start)]=rows
    write_json(out/"development_diagnosis.json",result)
    print(result,flush=True)
