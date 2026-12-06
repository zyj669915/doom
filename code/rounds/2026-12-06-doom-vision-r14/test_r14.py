"""Geometry and colour tests independent of the ViZDoom subprocess."""
import unittest
import numpy as np
from scipy.sparse import csr_matrix
from arena import project_views,Layout,Arena,angular_pulse,NEUTRAL_RGB
from colour_controller import ColourConnectome,linear_rgb,chromatic_probe,DEFAULT_ROOT
from controller import eye_directions
from experiment import teacher,SyntheticArena


def cameras():
    views=[]
    for pitch in (0,55,-55):
        for yaw in (0,60,120,180,240,300):
            colour=np.array([30,120,240],np.uint8) if yaw==60 else np.array([240,30,120],np.uint8) if yaw==300 else np.array([80,80,80],np.uint8)
            frame=np.broadcast_to(colour,(240,320,3)).copy()
            views.append((frame,np.array([48,0,41,yaw,pitch,90.])))
    return views


class Tests(unittest.TestCase):
    def test_multiview_full_coverage_and_left_right(self):
        d=eye_directions(DEFAULT_ROOT,1771)
        rgb,covered=project_views(d,cameras(),0)
        self.assertTrue(covered.all())
        self.assertEqual(rgb.shape,(1771,3))
        # An eye ray at +60 degrees looks left, -60 degrees right.
        bearings=np.deg2rad([60,-60]);rays=np.column_stack((np.cos(bearings),np.sin(bearings),np.zeros(2)))
        value,_=project_views(rays,cameras(),0)
        np.testing.assert_allclose(value,np.array([[30,120,240],[240,30,120]])/255,atol=1e-6)

    def test_colour_not_collapsed(self):
        net=ColourConnectome.__new__(ColourConnectome)
        net.n=4;net.inputs=np.array([0]);net.input_col=np.array([0]);net.blue=np.array([1]);net.blue_col=np.array([0]);net.green=np.array([2]);net.green_col=np.array([0]);net.directions=np.array([[1,0,0]])
        net.alpha=np.float32(.75);net.baseline=np.float32(linear_rgb(.5));net.colour=True;net.dn=np.array([3]);net.motors=np.array([3]);net.W=csr_matrix(np.array([[0,0,0,0],[0,0,0,0],[0,0,0,0],[0,1,0,0]],np.float32))
        result=chromatic_probe(net)
        self.assertLess(result['lamina_drive_max_diff'],1e-5)
        self.assertGreater(result['r8_blue_drive_mean_diff'],.1)
        self.assertGreater(result['dn_state_l2'],.01)

    def test_teacher_sign_matches_world_yaw(self):
        for y in (-90,90):
            l=Layout('toy',1,y);a=SyntheticArena(l,None)
            command=teacher(l,a.pose());a.act(command)
            self.assertEqual(np.sign(a.yaw),np.sign(y))
        blank=Layout('toy',2,0,target=False);np.testing.assert_array_equal(teacher(blank,[48,0,0,0]),0)

    def test_small_angular_correction_respects_negative_rate(self):
        for rate in (-1.,1.):
            for error in (-5.,-2.,2.,5.,-30.,30.):
                v,t=angular_pulse(error,rate,120)
                self.assertEqual(np.sign(v*rate),np.sign(error))
                if abs(error)<6:self.assertEqual(t,1)
        a=Arena.__new__(Arena);a.yaw_rate=-1.;a.pitch_rate=1.;pos=np.array([0.,0.,0.,0.]);calls=[]
        a.value=lambda k:pos[2 if k=='ANGLE' else 3]
        def pulse(turn=0.,pitch=0.,forward=0.,tics=3):
            calls.append((turn,pitch,tics));pos[2]+=turn*a.yaw_rate*tics;pos[3]+=pitch*a.pitch_rate*tics
        a._pulse=pulse
        self.assertLess(abs(a.turn_to(3.)),1.2);self.assertLess(calls[0][0],0)
        self.assertLess(abs(a.turn_to(-2.)),1.2);self.assertGreater(calls[-1][0],0)
        self.assertLess(abs(a.pitch_to(4.)),1.2)

    def test_forward_demand_preserves_scale_and_zero(self):
        # Calibrated fake engine: 0.30 unit per button per 1 tic. Verifies
        # the interface law, not actual ViZDoom inertia or quantization.
        for desired in (0.,.2,.684,1.92,5.,19.):
            a=Arena.__new__(Arena);pos=np.array([0.,0.,0.,0.]);calls=[]
            a.pose=lambda:pos.copy();a.settle=lambda:None
            def pulse(turn=0.,pitch=0.,forward=0.,tics=3):
                calls.append((forward,tics));pos[0]+=.3*forward*tics
            a._pulse=pulse
            got=a.forward_to(desired)
            if desired<=.2:
                self.assertEqual(got,0.);self.assertEqual(calls,[])
            else:
                self.assertLess(abs(got-desired),max(.3,.06*desired))
                self.assertTrue(all(t==1 for _,t in calls))
                if desired<2:self.assertLess(calls[0][0],7.)

    def test_unobserved_colour_and_luminance_have_no_drive(self):
        net=ColourConnectome.__new__(ColourConnectome)
        net.n=6;net.directions=np.array([[1,0,0],[-1,0,0]]);net.inputs=np.array([0,1]);net.input_col=np.array([0,1]);net.blue=np.array([2,3]);net.blue_col=np.array([0,1]);net.green=np.array([4,5]);net.green_col=np.array([0,1]);net.baseline=np.float32(linear_rgb(NEUTRAL_RGB));net.colour=True
        rgb=np.array([[.2,.9,.6],[1.,1.,1.]],np.float32)
        a=net.drive(rgb,visible=np.array([True,False]));rgb[1]=0
        b=net.drive(rgb,visible=np.array([True,False]))
        np.testing.assert_array_equal(a[[1,3,5]],0.);np.testing.assert_array_equal(a,b)
        self.assertGreater(np.max(abs(a[[0,2,4]])),.01)
        np.testing.assert_allclose(net.drive(np.full((2,3),NEUTRAL_RGB,np.float32)),0,atol=1e-7)

    def test_wider_fov_improves_pitch_limited_coverage(self):
        dirs=eye_directions(DEFAULT_ROOT,1771);frame=np.zeros((240,320,3),np.uint8)
        def coverage(fov):
            views=[(frame,np.array([48,0,41,yaw,pitch,fov])) for pitch in (0,30,-50) for yaw in range(0,360,60)]
            return project_views(dirs,views,0)
        rgb,a=coverage(90);rgb2,b=coverage(120)
        self.assertGreater(int(b.sum()),int(a.sum()));self.assertGreaterEqual(int(b.sum()),1750)
        np.testing.assert_allclose(rgb2[~b],NEUTRAL_RGB)


if __name__=='__main__':unittest.main()
