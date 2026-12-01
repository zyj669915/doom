"""Headless Level 1 ViZDoom pilot with a frozen neural turn controller."""
import argparse
import csv
import math
import sys

import numpy as np
from PIL import Image

from shared import BRAIN_MANIFEST, DT, FRAME_MS, GRAPH, OUT, arm, read, write_json
from learning_infra import SPLITS, Step, checkpoint, reward_turn, toy_rule, training_admission

MAX_TICKS=14
TARGET_TYPES={"Cacodemon","DoomImp","Demon"}
ENGINE_ANGLE_TOL=0.1


class TurnEnvironment:
    """Interface exposes only RGB to policies; scoring reads actor telemetry."""

    def __init__(self, seed):
        self.seed=seed
        self.native=None

    def reset(self):
        self.close()
        game_cls=arm("D","loop").Game
        self.native=game_cls(seed=self.seed,scenario="basic",spectator=True)
        self.ticks=0
        self.settled=0
        self.done=False
        self.target_id=None
        # Fixed course offset, independent of actors and measurements.
        turn_deflect=6 if self.seed % 20 == 7 else -6
        for _ in range(4):
            self.native.act({"turn":turn_deflect,"forward":0.0,"attack":False})
        x=self.telemetry()
        if x is None:
            raise RuntimeError("no target present at reset")
        self.target_id=x["target_id"]
        return self.native.pixels()

    def telemetry(self):
        scene=self.native.spectator()
        if scene is None:
            return None
        matching=[o for o in scene["objects"] if o["name"] in TARGET_TYPES
                  and (self.target_id is None or o["id"]==self.target_id)]
        if len(matching)!=1:
            return None
        target=matching[0]
        p=scene["player"]
        angle=math.degrees(math.atan2(target["y"]-p["y"],target["x"]-p["x"]))
        error=(angle-p["angle"]+180)%360-180
        return {"target_id":target["id"],"target_type":target["name"],
                "bearing_error_deg":error,"target_x":target["x"],"target_y":target["y"],
                "player_x":p["x"],"player_y":p["y"],"heading_deg":p["angle"]}

    def step(self, turn):
        if self.done:
            raise RuntimeError("episode already ended")
        b=self.telemetry()
        self.native.act({"turn":float(turn),"forward":0.0,"attack":False})
        self.ticks+=1
        a=self.telemetry()
        terminated=self.native.game.is_episode_finished() or a is None
        success=bool(a is not None and abs(a["bearing_error_deg"])<=4.)
        self.settled=self.settled+1 if success else 0
        # Every trial keeps the same fixed horizon; success is its last three tics.
        truncated=bool(self.ticks>=MAX_TICKS and not terminated)
        self.done=terminated or truncated
        packed={} if a is None else dict(a)
        packed["success_at_horizon"]=bool(truncated and self.settled>=3)
        reward=reward_turn(b["bearing_error_deg"],a["bearing_error_deg"],turn,packed["success_at_horizon"]) if a else -1.
        return Step(None if self.done else self.native.pixels(),reward,terminated,truncated,packed)

    def close(self):
        if self.native is not None:
            self.native.close()
            self.native=None


class NeuralTurn:
    def __init__(self, mode):
        self.mode=mode
        m=arm("D","brain")
        self.brain=m.StimBrain(GRAPH)
        self.retina=arm("D","retina").Retina(self.brain.uv,mode="lattice")
        self.decoder=arm("D","readout").MeasuredReadout(read(BRAIN_MANIFEST),None,self.brain.n)
        entries=self.decoder.entries
        self.indices=np.array([r["index"] for r in entries],dtype=np.int32)
        cross_eye=[]
        for typ in ("DNa02","DNp20"):
            l,r=(next(e["index"] for e in entries if e["type"]==typ and e["side"]==side) for side in ("L","R"))
            cross_eye.append((l,r))
        self.cross_eye=cross_eye

    def action(self, frame, tick, shuffle_flags):
        resp=self.retina.step(np.zeros_like(frame) if self.mode=="black" else frame)
        counts,_=self.brain.step(resp,FRAME_MS,retina_gain_vec=20*self.retina.rgain)
        control=counts
        if self.mode=="neural_scramble" and shuffle_flags[tick]:
            control=counts.copy()
            for l,r in self.cross_eye:
                control[l],control[r]=counts[r],counts[l]
        a=self.decoder.decode(control,FRAME_MS/1000)
        return a,counts,resp


def policy(mode, seed, replay_actions=None):
    rng=np.random.default_rng(seed+163)
    scramble=np.concatenate([rng.permutation([False,False,True,True]) for _ in range(4)])
    rng=np.random.default_rng(seed+177)
    neural=NeuralTurn(mode) if mode in ("real","black","neural_scramble") else None
    randomized = rng.permutation(np.abs(replay_actions)) * rng.choice([-1,1],MAX_TICKS) if mode=="random" else None

    def select(frame,tick):
        if neural:
            x,c,r=neural.action(frame,tick,scramble)
            return x["turn"],x,c,r
        if mode=="random":
            value=float(randomized[tick])
        elif mode=="constant":
            value=1.
        elif mode=="replay":
            value=float(replay_actions[tick])
        else:
            value=0.
        return value,{},None,None
    return select


def episode(out,mode,seed,check,replay_actions=None,gif=False):
    env=TurnEnvironment(seed)
    rows=[]
    samples=[]
    exposures=[]
    frames=[]
    try:
        frame=env.reset()
        first=env.telemetry()
        start=first["bearing_error_deg"]
        eligible=8.<=abs(start)<=65.
        if not eligible:
            return {"mode":mode,"seed":seed,"status":"INELIGIBLE","start_error_deg":start,
                    "trace_ticks":0,"first":first,"scenario_assets":env.native.assets},rows
        choose=policy(mode,seed,replay_actions)
        if gif:
            frames.append(Image.fromarray(frame).resize((320,240)))
        static=True
        for k in range(MAX_TICKS):
            check()
            turn,decoded,spikes,response=choose(frame,k)
            if spikes is not None:
                samples.append(spikes.copy())
                exposures.append(response.copy())
            z=env.step(turn)
            if z.info:
                static &= (z.info["target_x"],z.info["target_y"])==(first["target_x"],first["target_y"])
            rows.append({"mode":mode,"seed":seed,"tick":k+1,"neural_ms_accumulated":
                (k+1)*FRAME_MS if samples else 0,"doom_s":(k+1)/35,"turn_cmd":turn,
                "shadow_forward":decoded.get("forward",""),"shadow_attack":decoded.get("attack",""),
                "total_spikes":int(spikes.sum()) if spikes is not None else "",
                "target_error":z.info.get("bearing_error_deg",""),"heading_deg":z.info.get("heading_deg",""),
                "reward":z.reward,"terminated":z.terminated,"truncated":z.truncated})
            if z.pixels is None:
                break
            frame=z.pixels
            if gif:
                frames.append(Image.fromarray(frame).resize((320,240)))
        errors=[abs(e["target_error"]) for e in rows if e["target_error"]!=""]
        ans={"mode":mode,"seed":seed,"status":"VALID" if static and len(errors)==MAX_TICKS else "INVALID",
             "first":first,"scenario_assets":env.native.assets,"start_error_deg":start,"trace_ticks":len(rows),
             "mae_deg":float(np.mean(errors)) if errors else None,
             "final_error_deg":errors[-1] if errors else None,"target_static":bool(static),
             "max_abs_turn_deg":max(abs(x["turn_cmd"]) for x in rows),"success":z.info.get("success_at_horizon",False) if rows else False,
             "truncated":z.truncated if rows else False,"score_reward":sum(x["reward"] for x in rows)}
        if samples:
            with (out/f"{seed}_{mode}_neural.npz").open("xb") as f:
                np.savez_compressed(f, counts=np.asarray(samples),retina=np.asarray(exposures))
        if frames:
            frames[0].save(out/f"{seed}_{mode}.gif",save_all=True,append_images=frames[1:],loop=0,duration=100)
        return ans,rows
    finally:
        env.close()


def run(out,check):
    # Validate reset/step and angle observation before the main arms. Geometry
    # remains exclusively in the evaluator. Smoke has its own development seed.
    with_env=TurnEnvironment(SPLITS["development"][0])
    try:
        smoke_frame=with_env.reset()
        before=with_env.telemetry()
        obs=with_env.step(6)
        after=obs.info
        step_deg=(after["heading_deg"]-before["heading_deg"]+180)%360-180
        assert smoke_frame.shape == (480,640,3) and abs(abs(step_deg)-6)<ENGINE_ANGLE_TOL
    finally:
        with_env.close()
    write_json(out/"smoke.json", {"headless":True,"shape":list(smoke_frame.shape),"step_actual_deg":step_deg})
    seedlist=SPLITS["validation"]
    # Probe only the predeclared seed resets, before any controller runs.
    for seed in seedlist:
        env=TurnEnvironment(seed)
        try:
            env.reset()
            print("startup",seed,env.telemetry(),flush=True)
        finally:
            env.close()
        check()
    records=[]
    with (out/"actions.csv").open("x",encoding="utf-8",newline="") as line:
        writer=None
        real_sequences={}
        def save(mode,seed,replay=None):
            nonlocal writer
            ans,rows=episode(out,mode,seed,check,replay,gif=(mode=="real" and seed==seedlist[0]))
            if rows:
                if writer is None:
                    writer=csv.DictWriter(line,fieldnames=list(rows[0]))
                    writer.writeheader()
                writer.writerows(rows)
                line.flush()
            records.append(ans)
            print(mode,seed,ans["status"],ans.get("mae_deg"),ans.get("success"),flush=True)
            return rows
        for seed in seedlist:
            real_sequences[seed]=[r["turn_cmd"] for r in save("real",seed)]
        for seed in seedlist:
            other=seedlist[1] if seed==seedlist[0] else seedlist[0]
            replay=(real_sequences[other]+[0.]*MAX_TICKS)[:MAX_TICKS]
            for mode in ("zero","random","constant","replay","black","neural_scramble"):
                check()
                same=(real_sequences[seed]+[0.]*MAX_TICKS)[:MAX_TICKS]
                save(mode,seed,same if mode=="random" else replay)
    comparison={}
    for seed in seedlist:
        valid=[r for r in records if r["seed"]==seed and r["status"]=="VALID"]
        paired=bool(len(valid)==7 and all(r["first"]==valid[0]["first"] for r in valid))
        comparison[str(seed)]={"scene_seed_matched":paired,
            "passed_mvp_A":paired and valid[0]["success"] and all(valid[0]["mae_deg"]<v["mae_deg"] for v in valid[1:])}
    write_json(out/"game_summary.json",{"status":"SUPPORTED" if all(x["passed_mvp_A"] for x in comparison.values())
        else "INCONCLUSIVE","mode_comparison":comparison,"episodes":records,"frozen_control":"turn-only measured readout",
        "truncation_tics":MAX_TICKS,"dt_ms":DT,"neural_ms_per_game_tic":FRAME_MS})
    denied=None
    try:
        training_admission({})
    except PermissionError as exc:
        denied=str(exc)
    assert denied
    checkpoint(out/"checkpoint_schema_smoke",[BRAIN_MANIFEST],np.array([1.,2.]),np.array([1.,2.]),
               {"status":"schema smoke, synthetic parameters","split":SPLITS,"plasticity":False})
    write_json(out/"training_fixture.json",{"internal_updates":0,"admission":denied,
                      "toy_micrograph":toy_rule(),"splits":SPLITS})


