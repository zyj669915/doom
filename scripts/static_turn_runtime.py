"""静态 DNa02 读出：不减去当前画面的慢参考，不接收目标坐标。"""
import numpy as np
from scipy.sparse import csr_matrix
from probe_visual_target import GradedT4T5Runtime


def apply_checkpoint(net, path):
    """仅应用到独立 net 实例；禁止新增边、反号或重复边。"""
    with np.load(path, allow_pickle=False) as z:
        target, source = z['target'], z['source']
        original, gain = z['original'], z['gain']
    if not (target.ndim == source.ndim == original.ndim == gain.ndim == 1
            and len(target) == len(source) == len(original) == len(gain)):
        raise ValueError('突触检查点形状不匹配')
    if not np.isfinite(gain).all() or np.any(gain <= 0):
        raise ValueError('增益必须有限且为正')
    if len(set(zip(target.tolist(), source.tolist()))) != len(target):
        raise ValueError('检查点含重复边')
    current = np.asarray(net.W[target, source]).ravel()
    np.testing.assert_allclose(current, original, rtol=1e-6, atol=0)
    if np.any(original == 0):
        raise ValueError('不允许新增边')
    delta = csr_matrix((original * (gain - 1), (target, source)), shape=net.W.shape, dtype=np.float32)
    net.W = (net.W + delta).tocsr()


class StaticTurnRuntime(GradedT4T5Runtime):
    """保留原有动作，仅以固定量程解码左 DNa02 减右 DNa02。"""
    def __init__(self, net, turn_scale):
        if not np.isfinite(turn_scale) or turn_scale <= 0:
            raise ValueError('量程必须有限且为正')
        self.turn_scale = float(turn_scale)
        super().__init__(net, mode='biological')

    @staticmethod
    def decode_turn(left, right, scale):
        requested = (left - right) / scale
        return float(np.clip(requested, -1, 1)), float(requested)

    def step(self, rgb, visible, connected=True, blank=False):
        command = super().step(rgb, visible, connected=connected, blank=blank)
        left, right = command['raw']['left'], command['raw']['right']
        turn, requested = self.decode_turn(left, right, self.turn_scale)
        command['turn'] = turn
        command['turn_diagnostics'] = dict(observed_left_minus_right=float(left-right),
                                           scale=self.turn_scale, before_clip=requested,
                                           at_limit=abs(requested) >= 1,
                                           readout='static_DNa02_no_scene_reference')
        return command
