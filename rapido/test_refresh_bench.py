"""Synthetic checks of the edit workload."""
import unittest
import numpy as np
from .refresh_bench import choose, revise, schedule


class EditTest(unittest.TestCase):
    def test_offsets(self):
        v = np.broadcast_to(np.arange(28,dtype=np.uint8)[:,None,None], (28,512,512)).copy()
        pts = choose(v)
        self.assertEqual(len(set(pts)),3)
        v1 = revise(v, pts[:1])
        v2 = revise(v, pts)
        for y,x,k in pts:
            self.assertEqual(v2[6,y,x],6+k)
            self.assertEqual(v2[22,y,x],22+k)
            self.assertEqual(v2[16,y-64,x],16)
        np.testing.assert_array_equal(v2[:6],v[:6])
        np.testing.assert_array_equal(v2[23:],v[23:])
        y,x,k=pts[0]
        self.assertEqual(v2[12,y,x],v1[12,y,x])

    def test_balanced(self):
        spec = {"surfaces":[{"name":"a"},{"name":"b"}]}
        seq = list(schedule(spec))
        self.assertEqual(len(seq),20)
        self.assertEqual(len(set(seq)),20)
        self.assertEqual({r[2] for r in seq[4::4]}, {"update","box","fresh","cache"})
