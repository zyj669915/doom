"""Optional CPU-only, row-parallel CSR multiplication, same float32 accumulation order."""
import numpy as np
from numba import njit,prange,set_num_threads


@njit(parallel=True,cache=True)
def multiply(ptr,col,data,x):
    y=np.empty((len(ptr)-1,1),np.float32)
    for i in prange(len(ptr)-1):
        s=np.float32(0)
        for j in range(ptr[i],ptr[i+1]):
            s+=data[j]*x[col[j],0]
        y[i,0]=s
    return y


class Matrix:
    def __init__(self,w):
        self.w=w
        self.args=(w.indptr,w.indices,w.data)
        assert w.data.dtype==np.float32

    def __matmul__(self,x):
        if x.shape!=(self.w.shape[1],1) or x.dtype!=np.float32:
            return self.w@x
        return multiply(*self.args,x)


def parallelize(sensor):
    set_num_threads(5)
    for obj in (sensor.net,sensor.motor):
        original=obj.W
        parallel=Matrix(original)
        x=np.random.default_rng(30).normal(size=(original.shape[1],1)).astype(np.float32)
        np.testing.assert_array_equal(original@x,parallel@x)
        obj.W=parallel


if __name__=='__main__':
    import time
    from tracker import Sensor,load_npz,Path
    sen=Sensor()
    frames=load_npz(Path('runs/r30-motion-train/motion.npz'))['frames'][:8]
    for i in range(2):
        if i:
            parallelize(sen)
        sen.motor.reset()
        start=time.perf_counter()
        results=[sen.read(x)[1] for x in frames]
        print('mean seconds', (time.perf_counter()-start)/len(frames),results)
        if i:
            np.testing.assert_array_equal(reference,results)
        reference=results
