"""Opt-in biological turn decoder using R19's reference and an explicit range."""
import numpy as np

from hybrid_runtime import GradedT4T5Runtime
from r18_acceptance import DT, NEURAL_SUBSTEPS
from r19_motion_audit import REFERENCE_TAU, contrast_input, turn_difference


class AdaptiveTurnRuntime(GradedT4T5Runtime):
    """Preserve the actual neural state and movement. Adapt the turn readout."""

    def __init__(self, net, turn_scale=None):
        super().__init__(net, mode='biological')
        self.turn_scale = float(self.base.decoder.cal['turn_scale'] if turn_scale is None else turn_scale)
        if not np.isfinite(self.turn_scale) or self.turn_scale <= 0:
            raise ValueError('Turn scale must be positive and finite')
        self.reference_blend = np.float32(-np.expm1(-DT / REFERENCE_TAU))

    def reset(self):
        super().reset()
        self.reference_graded = self.grey.copy()
        self.reference_state = self.base.state.copy()
        self.reference_rgb = None
        self.previous_mask = None

    def step(self, rgb, visible, connected=True, blank=False):
        rgb = np.asarray(rgb, dtype=np.float32).reshape(1, len(self.net.directions), 3)
        mask = np.asarray(visible, dtype=bool).reshape(1, len(self.net.directions))
        if blank:
            mask = np.zeros_like(mask)
        command = super().step(rgb, mask, connected=connected, blank=blank)
        if self.reference_rgb is None:
            self.reference_rgb = rgb.copy()
            self.previous_mask = mask
        self.reference_rgb += self.reference_blend * (rgb - self.reference_rgb)
        fresh = ~self.previous_mask | ~mask
        self.reference_rgb[fresh] = rgb[fresh]
        self.previous_mask = mask.copy()

        self.reference_graded = self._advance(self.reference_graded, contrast_input(self.reference_rgb, mask))
        proxy = np.clip((np.maximum(self.reference_graded[self.gidx], 0)
                         - np.maximum(self.neutral_g[self.gidx], 0)) * self.scale, -1, 1)
        if blank:
            proxy.fill(0)
        drive = self.net.drive(self.reference_rgb, visible=mask)
        state = self.reference_state
        for _ in range(NEURAL_SUBSTEPS):
            state[self.ridx] = proxy
            propagated = self.net.W @ state if connected else np.zeros_like(state)
            state = (1 - self.net.alpha) * state + self.net.alpha * np.tanh(propagated + drive)
        state[self.ridx] = proxy
        self.reference_state = state

        observed = command['raw']['right'] - command['raw']['left']
        reference = float(turn_difference(state, self.base.indices)[0])
        adaptive = observed - reference
        requested = -adaptive / self.turn_scale
        command['turn'] = float(np.clip(requested, -1, 1))
        command['turn_diagnostics'] = dict(observed_right_minus_left=observed, reference_right_minus_left=reference,
                                           adaptive_right_minus_left=adaptive, scale=self.turn_scale,
                                           before_clip=requested, at_limit=abs(requested) >= 1)
        return command
