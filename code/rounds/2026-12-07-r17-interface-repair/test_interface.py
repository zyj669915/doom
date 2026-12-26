"""Regression of the *production* named runtime and Arena, not R16 reference."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from unittest.mock import Mock,patch

HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'2026-12-07-fly-brain-live'))
from named_runtime import NamedRuntime,VISUAL_BASELINE,NEURAL_SUBSTEPS
from arena import Arena
import named


class Tests(unittest.TestCase):
    def decoder(self,mode='biological'):
        return named.NamedDecoder(mode,dict(turn_scale=1.,move_scale=1.,attack_threshold=.5))
    def test_direction_before_clipping_and_signed_move(self):
        d=self.decoder();raw=dict(left=2.,right=2.2,forward=.1,back=.5,attack=0.)
        c=d.decode(raw);self.assertAlmostEqual(c['turn'],-.2);self.assertAlmostEqual(c['move'],-.4)
        r=d.decode(raw|dict(left=2.2,right=2.));self.assertAlmostEqual(r['turn'],.2)
        self.assertEqual(d.decode(raw|dict(left=4.,right=4.))['turn'],0)
    def test_event_threshold_is_not_always_on(self):
        d=self.decoder();raw=dict(left=0.,right=0.,forward=0.,back=0.,attack=0.)
        self.assertEqual([d.decode(raw|{'attack':x})['attack'] for x in (0,.1,.49,.75,.9,.1,.6)],[False,False,False,True,False,False,True])
    def test_bci_no_back_channel(self):
        d=self.decoder('bci');c=d.decode(dict(left=0,right=1,forward=-.5,attack=0));self.assertEqual(c['move'],0);self.assertEqual(c['turn'],-1)
        self.assertEqual(named.MODE_SLOTS['biological']['forward'][0],'DNp09');self.assertEqual(named.MODE_SLOTS['bci']['left'][0],'DNp20')
    def test_real_engine_adapter_signed_and_subresolution_mock(self):
        a=Arena.__new__(Arena);a.enable_attack=True;a.pending_yaw=0.;a.pending_move=0.;pos=np.zeros(4);calls=[]
        a.pose=lambda:pos.copy();a.value=lambda k:pos[2];a.settle=lambda:None
        def turn_to(target,tol):pos[2]=target;return 0.
        a.turn_to=turn_to
        def pulse(turn=0.,pitch=0.,forward=0.,tics=1,attack=False):
            calls.append((forward,attack));ang=np.deg2rad(pos[2]);pos[:2]+=.3*forward*tics*np.array([np.cos(ang),np.sin(ang)])
        a._pulse=pulse
        a.act([.03,-.056,0]);self.assertLess(pos[0],0);self.assertEqual(pos[2],0)
        a.act([.03,0,1]);self.assertGreater(pos[2],0);self.assertTrue(any(x[1] for x in calls))
        before=pos.copy();a.act([0,0,0]);np.testing.assert_array_equal(pos,before)
    def test_game_pulse_vector_and_disabled_event(self):
        a=Arena.__new__(Arena);calls=[];a.game=SimpleNamespace(make_action=lambda action,tics:calls.append((action,tics)))
        a.enable_attack=True;a._pulse(attack=True,tics=1);a._pulse(tics=1)
        self.assertEqual(calls,[([0.,0.,0.,1.],1),([0.,0.,0.,0.],1)])
        a.enable_attack=False
        with self.assertRaises(RuntimeError):a._pulse(attack=True)
    def test_runtime_mask_and_blank_reach_same_production_step(self):
        r=NamedRuntime.__new__(NamedRuntime);r.decoder=self.decoder();r.indices={k:np.array([i]) for i,k in enumerate(named.MODE_SLOTS['biological'])};r.state=np.zeros((5,1));seen=[]
        r.net=SimpleNamespace(step_rgb=lambda rgb,state,steps,connected,visible:(seen.append((steps,connected,visible.copy())) or state))
        r.step(np.ones((2,3)),[True,False]);self.assertEqual(seen[-1][0],NEURAL_SUBSTEPS);np.testing.assert_array_equal(seen[-1][2],[[True,False]])
        r.step(np.ones((2,3)),[True,False],blank=True);self.assertFalse(seen[-1][2].any())

    def test_engine_close_idempotent(self):
        a=Arena.__new__(Arena);a._closed=False;calls=[];a.game=SimpleNamespace(close=lambda:calls.append(True))
        a.close();a.close();self.assertEqual(calls,[True])

    def test_failed_constructor_closes_instance(self):
        from arena import Layout
        game=Mock();game.init.side_effect=RuntimeError('test initialization failure')
        with patch('arena.vzd.DoomGame',return_value=game),patch('arena.make_map',return_value=Path('test.wad')):
            with self.assertRaisesRegex(RuntimeError,'test initialization failure'):
                Arena(Layout('test',1,0),Path('.'))
        game.close.assert_called_once_with()


if __name__=='__main__':unittest.main()
