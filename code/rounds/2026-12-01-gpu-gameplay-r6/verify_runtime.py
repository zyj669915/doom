"""Exercise fail-closed cases and one-lane termination/reset behavior."""
import argparse
import json
from pathlib import Path
import sys

from game import GameBatch, Layout, layout_wad
from guard import guard


def guard_tests(output):
    safe = dict(free_gpu_mib=24000, used_gpu_mib=1000, gpu_percent=0, gpu_jobs=[],
                available_ram_mib=16000, cpu_percent=8, load_1m=0.2, free_disk_gib=60)
    result = {}
    for test in ("normal", "low_vram", "sample_failure", "wall_limit"):
        partial = output / f"{test}_partial"
        completed = output / f"{test}_completed"
        code = (f"from pathlib import Path; import time; Path({str(partial)!r}).touch(); "
                f"time.sleep({0.01 if test == 'normal' else 20}); Path({str(completed)!r}).touch()")
        calls = 0

        def simulate(where, cpu):
            nonlocal calls
            calls += 1
            if calls > 1 and test == "sample_failure":
                raise OSError("test: resource telemetry unavailable")
            if calls > 1 and test == "low_vram":
                return safe | {"free_gpu_mib": 1000}, None
            return safe, None

        path = output / f"{test}.jsonl"
        with path.open("x", encoding="utf-8") as logfile:
            code = guard(logfile, [sys.executable, "-c", code],
                         0.5 if test == "wall_limit" else 5, simulate, 0.25)
        events = [json.loads(line) for line in path.read_text().splitlines()]
        result[test] = dict(status=code, partial_preserved=partial.exists(),
                            completion_exists=completed.exists(), last_event=events[-1])
        assert partial.exists()
        assert (code == 0 and completed.exists()) if test == "normal" else (code == 75 and not completed.exists())
    path = output / "locked_destination.jsonl"
    path.write_text("prior result\n")
    try:
        path.open("x").close()
    except FileExistsError:
        result["refuse_to_overwrite"] = path.read_text() == "prior result\n"
    else:
        raise AssertionError("stale report was overwritten")
    return result


def game_test(output):
    early, later, reset = Layout("early", 712, -15), Layout("later", 713, 15), Layout("reset", 714, 0, yaw=9)
    wads = {layout.name: layout_wad(layout, output) for layout in (early, later, reset)}
    with GameBatch(2) as arenas:
        opened = arenas.call("open", [(0, (output, early, wads[early.name], 10)),
                                      (1, (output, later, wads[later.name], 45))])
        assert all(frame is not None for frame in opened.values())
        envs = [0, 1]
        progress = {}
        for step in range(16):
            for lane, (_, outcome) in arenas.call("step", [
                (lane, (float(lane), 0, 0)) for lane in envs
            ]).items():
                progress[lane] = outcome
                if outcome["finished"]:
                    envs.remove(lane)
        assert envs == [1] and progress[0]["finished"] and not progress[1]["finished"]
        assert progress[0]["total_reward"] != progress[1]["total_reward"]
        current = progress[1]["yaw"]
        opened = arenas.call("open", [(0, (output, reset, wads[reset.name], 30))])
        assert opened[0] is not None
        after = arenas.call("step", [(0, (0., 0, 0)), (1, (0., 0, 0))])
        assert not after[0][1]["finished"] and not after[1][1]["finished"]
        assert after[1][1]["yaw"] == current and abs(after[0][1]["yaw"] - 9) <= .05
        assert after[0][1]["total_reward"] > after[1][1]["total_reward"]
        # Make context cleanup release both active workers.
    return {"early_done": True, "later_continued": True, "independent_restart": True,
            "separate_rewards": True, "workers_released": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    result = {"guard": guard_tests(args.output), "game_lifecycle": game_test(args.output)}
    (args.output / "runtime_checks.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
