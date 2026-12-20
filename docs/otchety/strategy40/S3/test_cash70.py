import unittest
import numpy as np
from cash70 import account, episodes
from peer_cash70 import daily
from author70 import execute


class Ledger(unittest.TestCase):
    def test_strict_execution(self):
        for seed in range(6):
            rng = np.random.default_rng(seed)
            shape = (540, 17)
            o = rng.uniform(75, 110, shape)
            o[rng.random(shape) < .05] = np.nan
            c = o * rng.uniform(.98,1.02,shape)
            div = np.where((rng.random(shape) < .02) & np.isfinite(o), .2, 0)
            month = np.arange(len(o))//90
            right = rng.random((6,17)).argsort(axis=1)[month] < 3
            k = rng.random(shape) > .3
            for delay in (1, 2):
                ledger = execute(o, k, right, month, delay, delay, True)
                v = ledger['held']
                a, b = account(o,c,div,v), daily(o,c,div,v)
                for key in a:
                    np.testing.assert_allclose(a[key], b[key], atol=1e-12, rtol=0)
                r = episodes(dict(o=o,c=c,div=div), ledger)
                self.assertAlmostEqual(r['total_pp'], (a['G']-a['C']).sum()*100/17, places=9)


if __name__ == '__main__':
    unittest.main()
