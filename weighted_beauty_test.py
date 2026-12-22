import unittest
import numpy as np
from experiments.beauty_weighted import mix,overlap,semantic_rows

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

    def test_suffix_identity_even_with_mixed_and_unsupported_rows(self):
        counts=np.tile(np.array([[2,3],[0,0]]),(4,1,1))
        for shape in [(10,), (10,3)]:
            old=np.arange(np.prod(shape),dtype=np.float32).reshape(shape)
            new=old.copy()
            fresh=np.full_like(old,-1)
            for s,values in semantic_rows(counts,old[:6],fresh[:6]):
                new[s]=values
            for i in (0,2,4):
                np.testing.assert_allclose(new[i],0.4*old[i]+0.6*old[i+1])
                np.testing.assert_array_equal(new[i+1],fresh[i+1])
            np.testing.assert_array_equal(new[6:],old[6:])

    def test_norm_direction_cancellation_fallback_and_suffix(self):
        old=np.array([[3,0],[0,4],[-3,0],[0,0]]*4,dtype=np.float32)
        fresh=np.full_like(old,7)
        c=np.tile(np.array([[2,3,0,0],[1,0,1,0],[0,0,0,0],[0,1,0,0]]),(4,1,1))
        for name in ('input','output'):
            report={}
            result=old.copy()
            for s,x in semantic_rows(c,old,fresh,True,report,name):
                result[s]=x
            for i in range(3):
                x=result[4*i:4*i+4]
                np.testing.assert_allclose(x[0],np.array([1.2,2.4])*3.6/np.hypot(1.2,2.4),rtol=1e-6)
                np.testing.assert_array_equal(x[1:],[[0,0],[7,7],[0,4]])
                self.assertEqual(report[f'p{i+1}_{name}_zero_rows'],1)
                self.assertLess(report[f'p{i+1}_{name}_max_norm_error'],1e-6)
            np.testing.assert_array_equal(result[12:],old[12:])

    def test_bias_remains_linear(self):
        c=np.tile(np.array([[1,1],[0,0]]),(4,1,1))
        for _,x in semantic_rows(c,np.tile([2.,-4.],4),np.zeros(8),True,{},'bias'):
            np.testing.assert_array_equal(x,[-1.,0.])


class RoundOne(unittest.TestCase):
    def test_limit_reuse_ties_and_norm(self):
        from experiments.beauty_weighted import truncate, preserve_norm
        c=np.array([[4,4,4],[5,6,9],[0,0,0]])
        old=np.array([[3.,0.],[0.,4.],[5.,0.]])
        single=truncate(c,1)
        np.testing.assert_array_equal(single,[[4,0,0],[0,0,9],[0,0,0]])
        self.assertEqual(truncate(np.array([[6,1],[4,2]]),1).tolist(),[[6,0],[4,0]])
        two=truncate(c,2)
        np.testing.assert_array_equal(two,[[4,4,0],[0,6,9],[0,0,0]])
        raw=mix(two,old,np.ones_like(old))
        np.testing.assert_allclose(raw,[[1.5,2],[3,1.6],[1,1]])
        y,_=preserve_norm(two,old,raw)
        np.testing.assert_allclose(np.linalg.norm(y,axis=1),[3.5,4.6,np.sqrt(2)])

    def test_hungarian_relabels_both_maps_only(self):
        from experiments import beauty_weighted as w
        import tempfile,json
        from pathlib import Path
        from unittest.mock import patch
        c=np.tile([[6,5],[5,0]],(4,1,1))
        self.assertEqual(w.permutation(c),[1,0,3,2,5,4,6,7])
        with tempfile.TemporaryDirectory() as d, patch.object(w,'ROOT',Path(d),create=True), \
                patch.object(w,'OUT',Path(d),create=True):
            for n in (8,9):
                folder=Path(d)/f'temp_files/results_beauty/0-{n}TR_9-10TE/rqvae-collab'
                folder.mkdir(parents=True)
                x=int(n==9)
                data={'a':[x,512+x,1024+x,1536],'b':[1-x,513-x,1025-x,1537]}
                names=['only_0-8TR_clusters_colisionless.json','all_clusters_colisionless.json']
                for name in names:
                    (folder/name).write_text(json.dumps(data))
            w.prepare_hungarian()
            for name in names:
                result=json.loads((folder/('hungarian_to_0-8TR_9-10TE_'+name)).read_text())
                self.assertEqual(result['a'],[0,512,1024,1536])
                self.assertEqual(result['b'],[1,513,1025,1537])
                self.assertEqual(json.loads((folder/name).read_text()),data)
