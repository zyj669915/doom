"""Run the original-room benchmark with verified engine action-ready startup."""
import arena_pilot as original


class ReadyPanelNative(original.PanelNative):
    def __init__(self, seed, target_y):
        # Developer-seed probe measured 0 degrees at episode_start_time 1
        # and the requested signed delta at 14, matching packaged basic.cfg.
        super().__init__(seed,target_y,start_time=14)
        self.assets["episode_start_time"]=14


def run(out,check):
    original.PanelNative=ReadyPanelNative
    original.run(out,check)
