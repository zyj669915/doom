"""Exercise the real live CLI for two default-clock tics, without a display."""
from pathlib import Path
import sys


def run(output, check_limits):
    sys.path.insert(0, str(Path(r"D:\doom\code")))
    from live import loop

    # Only a read-only boundary check is added in this isolated interpreter.
    # No state, decoder, flags, graph, or game actions are modified by the guard.
    original_step = loop.StimBrain.step

    def step(brain, *args, **kwargs):
        check_limits()
        result = original_step(brain, *args, **kwargs)
        check_limits()
        return result

    loop.StimBrain.step = step
    try:
        loop.main(["--no-view", "--ticks", "2", "--log", str(output / "live_smoke.csv")])
    finally:
        loop.StimBrain.step = original_step
    return 0
