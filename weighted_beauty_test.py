import unittest
import numpy as np
from experiments.beauty_weighted import mix,overlap

class TestWeighted(unittest.TestCase):
    def test_overlap(self):
        def sid(a): return [a,3,7,9]
        old={i:sid(int(i>=2)) for i in range(6)}
        new={i:sid(0 if i<5 else 1) for i in range(7)}
        c=overlap(old,new,3)
        self.assertEqual(c.sum((1,2)).tolist(),[6]*4)
        self.assertEqual(c[0].tolist(),[[2,3,0],[0,1,0],[0,0,0]])
        for x in [np.array([10.,20.,-2.]),np.array([[10.,0.],[20.,0.],[-2.,0.]])]:
            result=mix(c[0],x,np.ones_like(x))
            np.testing.assert_allclose(result[0],x[0]*.4+x[1]*.6)
            np.testing.assert_array_equal(result[1],x[1])
            np.testing.assert_array_equal(result[2],np.ones_like(x[2]))

    def test_bad_offset(self):
        with self.assertRaises(AssertionError):
            overlap({0:[1,1,1,1]},{0:[1,4,7,10]},3)
