import unittest
import ast
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from controller import Connectome,sample_panorama,sample_perspective,fit_ridge


class ControllerTests(unittest.TestCase):
    def test_panorama_samples_distinct_rays_and_wraps(self):
        # Pixel centers at azimuth +/-135, +/-45 degrees.
        frame=np.tile(np.array([.1,.3,.7,.9],np.float32),(4,1))
        az=np.deg2rad([135,45,-45,-135,180,-180])
        directions=np.column_stack((np.cos(az),np.sin(az),np.zeros(len(az))))
        out=sample_panorama(frame,directions)
        np.testing.assert_allclose(out[:4],[.1,.3,.7,.9],atol=1e-6)
        np.testing.assert_allclose(out[4:], [.5,.5],atol=1e-6)

    def test_single_camera_does_not_duplicate_border_pixels(self):
        rays=np.array([[1,0,0],[0,1,0],[-1,0,0],[1,0,2]],dtype=np.float32)
        out,visible=sample_perspective(np.ones((10,20),np.float32),rays)
        np.testing.assert_array_equal(visible,[True,False,False,False])
        np.testing.assert_allclose(out,[1,.5,.5,.5])

    def test_real_causal_propagation_and_cut(self):
        net=Connectome.__new__(Connectome)
        net.n=3;net.inputs=np.array([0]);net.input_col=np.array([0])
        net.outputs=np.array([2]);net.directions=np.array([[1,0,0]])
        net.alpha=np.float32(1)
        net.W=csr_matrix(np.array([[0,0,0],[1,0,0],[0,1,0]],np.float32))
        state=net.step([1],net.state(),2)
        self.assertEqual(float(state[2,0]),0.)
        state=net.step([1],state,1)
        self.assertGreater(float(state[2,0]),0.)
        np.testing.assert_array_equal(net.step([1],net.state(),3,connected=False)[2],0)
        np.testing.assert_array_equal(net.step([.5],net.state(),3),0)

    def test_readout_zero_activity_has_zero_action(self):
        x=np.array([[1,0],[0,1],[-1,0]],np.float32)
        y=np.array([[1,0],[0,1],[-1,0]],np.float32)
        w=fit_ridge(x,y)
        np.testing.assert_array_equal(np.zeros(2)@w,0)

    def test_legacy_perspective_matches_corrected_sampler(self):
        root=Path(__file__).resolve().parent.parent/'2026-12-01-full-vision-r5'
        sys.path.insert(0,str(root))
        from visual_bridge_r5 import frame_to_columns
        rays=np.array([[1,0,0],[0,1,0],[-1,0,0],[1,0,2],[1,.1,.1]],np.float32)
        frame=np.full((10,20,3),255,np.uint8)
        expect,_=sample_perspective(frame.astype(np.float32)/255,rays)
        np.testing.assert_allclose(frame_to_columns(frame,rays),expect)

    def test_batched_legacy_encoder_matches_r5(self):
        # Historical runner imports a removed protocol file. Test its actual
        # FrameEncoder class independently of unrelated run configuration.
        root=Path(__file__).resolve().parent.parent
        sys.path.insert(0,str(root/'2026-12-01-full-vision-r5'))
        from visual_bridge_r5 import frame_to_columns
        source=(root/'2026-12-01-gpu-gameplay-r6'/'game_experiment.py').read_text(encoding='utf-8')
        cls=next(n for n in ast.parse(source).body if isinstance(n,ast.ClassDef) and n.name=='FrameEncoder')
        scope={'np':np}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),'<FrameEncoder>','exec'),scope)
        rays=np.array([[1,0,0],[0,1,0],[-1,0,0],[1,0,2],[1,.1,.1]],np.float32)
        frame=np.random.default_rng(1).integers(0,256,(480,640,3),dtype=np.uint8)
        np.testing.assert_allclose(scope['FrameEncoder'](rays)(frame),frame_to_columns(frame,rays),atol=1e-7)


if __name__=='__main__':
    unittest.main()
