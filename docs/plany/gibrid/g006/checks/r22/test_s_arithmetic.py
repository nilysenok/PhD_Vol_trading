from fractions import Fraction as F
import unittest
from mpmath import iv
import state
import fit
import intervals as num
from s_arithmetic import exact_market
from s_real_menu import RealLoadings


class SyntheticArithmetic(unittest.TestCase):
    def test_exact_factored_market(self):
        for k in range(7):
            new = [F(i + k + 1, i + 3) for i in range(22)]
            old = [F(i + 2, i + k + 4) for i in range(22)]
            self.assertEqual(exact_market(new, old), state.market(new, old))

    def test_loading_interval_contains_exact(self):
        rows = [dict(target_idx=i, T_S=F(i, 23), T_M=F(i % 3, 5), T_F=F(1),
                     Y=F(i + 1, 1000), mu_old=.002) for i in range(30)]
        model = RealLoadings(['AFLT'], {'AFLT': rows})
        iv.dps = 96
        centers, betas = model.evaluate(iv)
        for c in ['S', 'M', 'F']:
            center, beta = fit.loading(rows, 'T_' + c)
            lo, hi = num.endpoints(centers[c][0])
            self.assertLessEqual(lo, center)
            self.assertGreaterEqual(hi, center)
            lo, hi = num.endpoints(betas[c][0])
            self.assertLessEqual(lo, beta)
            self.assertGreaterEqual(hi, beta)


if __name__ == '__main__':
    unittest.main(verbosity=2)
