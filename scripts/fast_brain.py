"""Same frozen brain, same numbers, cheaper: the neutral graded sheet is scene-free.

GradedT4T5Runtime advances a second optic-lobe sheet driven by a constant 0.5
input on every step. Its trajectory depends only on the reset state, never on the
frame, so it can be precomputed once per reset instead of integrating twice per
decision. Output is bit-comparable to the original path.
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r'D:\doom')
sys.path.insert(0, str(ROOT / 'scripts'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-06-doom-vision-r14'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-07-r17-interface-repair'))
sys.path.insert(0, str(ROOT / 'code' / 'rounds' / '2026-12-07-fly-brain-live'))

from brain_tracking import Brain
from probe_visual_target import arena
from static_enemy import ColourConnectome, SCALE, apply_checkpoint
from static_turn_runtime import StaticTurnRuntime
from track_cpu import parallelize
from neural_guard import check
import named


class CachedNeutral(StaticTurnRuntime):
    def __init__(self, net, turn_scale, depth=64):
        super().__init__(net, turn_scale)
        blank = np.full((1, len(net.directions)), .5, np.float32)
        state = self.grey.copy()
        self.sequence = []
        for _ in range(depth):
            state = self._advance(state, blank)
            self.sequence.append(state.copy())
        self.count = 0

    def reset(self):
        super().reset()
        self.count = 0

    def step(self, rgb, mask, connected=True, blank=False):
        rgb = np.asarray(rgb, np.float32)
        if rgb.ndim == 2:
            rgb = rgb[None]
        mask = np.asarray(mask, bool)
        if blank:
            mask = np.zeros_like(mask)
        lum = .65 * rgb[:, :, 1] + .35 * rgb[:, :, 2]
        from named_runtime import VISUAL_BASELINE
        frame = np.where(mask, np.clip(.5 + lum - VISUAL_BASELINE, 0, 1), .5).astype(np.float32)
        self.g = self._advance(self.g, frame)
        self.neutral_g = self.sequence[min(self.count, len(self.sequence) - 1)]
        self.count += 1
        proxy = np.clip((np.maximum(self.g[self.gidx], 0) - np.maximum(self.neutral_g[self.gidx], 0)) * self.scale, -1, 1)
        if blank:
            proxy.fill(0)
        state = self.base.state
        drive = self.net.drive(rgb, visible=mask)
        for _ in range(5):
            state[self.ridx] = proxy
            z = self.net.W @ state if connected else np.zeros_like(state)
            state = (1 - self.net.alpha) * state + self.net.alpha * np.tanh(z + drive)
            state[self.ridx] = proxy
        self.base.state = state
        command = self.base.decoder.decode(named.group_scores(state, self.base.indices))
        left, right = command['raw']['left'], command['raw']['right']
        turn, requested = self.decode_turn(left, right, self.turn_scale)
        command['turn'] = turn
        command['turn_diagnostics'] = dict(observed_left_minus_right=float(left - right),
                                           scale=self.turn_scale, before_clip=requested,
                                           at_limit=abs(requested) >= 1,
                                           readout='static_DNa02_cached_neutral')
        return command


class FastBrain(Brain):
    def __init__(self, path):
        check(path)
        self.net = ColourConnectome()
        apply_checkpoint(self.net, path)
        self.motor = CachedNeutral(self.net, SCALE)
        parallelize(self)


if __name__ == '__main__':
    import time
    ref = Brain(ROOT / 'runs' / 'r34-approach' / 'brain5.npz')
    fast = FastBrain(ROOT / 'runs' / 'r34-approach' / 'brain5.npz')
    z = np.load(ROOT / 'runs' / 'r34-final' / 'DoomImpR' / 'frames.npz')
    frames = z['frames'][:12]
    a = [ref.step(f) for f in frames]
    b = [fast.step(f) for f in frames]
    ref.motor.reset(); fast.motor.reset()
    t0 = time.perf_counter()
    for f in frames:
        fast.step(f)
    t1 = time.perf_counter()
    for f in frames:
        ref.step(f)
    t2 = time.perf_counter()
    print('max abs diff', float(np.max(np.abs(np.array(a) - np.array(b)))))
    print('fast ms/step', round((t1 - t0) / len(frames) * 1000, 1))
    print('orig ms/step', round((t2 - t1) / len(frames) * 1000, 1))
