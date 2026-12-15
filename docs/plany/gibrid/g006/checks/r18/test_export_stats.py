import unittest
from fractions import Fraction as Q
from numeric import Expression as E
from export18 import metric,endpoints
from stats18 import weighted,price_diag,feature_diag
from composition import NAMES

class ExportStatsTests(unittest.TestCase):
    def test_exact_interval_NA(self):
        self.assertEqual(metric(Q(1,8))['status'],'exact')
        self.assertEqual(metric(Q(1,3))['status'],'interval')
        self.assertEqual(metric(E())['reason'],'zero')
        self.assertEqual(metric(None,'missing')['status'],'NA')
    def test_midpoint_no_context_round(self):
        lo=Q(10**80+1,10**80);hi=Q(10**80+2,10**80);a=endpoints(lo,hi)
        self.assertEqual(Q(a['point']),(lo+hi)/2);self.assertLessEqual(Q(a['lo']),Q(a['point']));self.assertLessEqual(Q(a['point']),Q(a['hi']))
    def test_nonterm_not_false_exact(self):
        a=metric(Q(1,7));self.assertEqual(a['status'],'interval');self.assertLessEqual(Q(a['lo']),Q(1,7));self.assertGreaterEqual(Q(a['hi']),Q(1,7))
    def sample(self):
        return weighted([dict(ticker=n,Y=1.,B=1.,XP=2.,answer=dict(S=[1.,2.,1.5,1.],C=[1.,2.,1.5,1.],mu=[1.,2.,1.5,.5]))for n in NAMES])
    def test_price_mass_not_changed_mass(self):
        r=self.sample();a=price_diag(r,'S',('J','R'),'R')
        self.assertEqual(a['n_eval'],17);self.assertEqual(a['n_changed'],17);self.assertEqual(a['changed_mass'],1)
        self.assertEqual(a['sum_d2'].value,Q(1,4));self.assertEqual(a['MSE_price'].value,0)
    def test_degenerate_price_zero(self):
        r=self.sample()
        for x in r:x['answer']['S']=[1.]*4
        a=price_diag(r,'S',('J','R'),'J');self.assertEqual(a['price_status'],'degenerate_price')
        self.assertEqual(a['meanDhat'].sign(),0);self.assertEqual(a['MSE_price'].sign(),0)
    def test_other_mu_not_rechoosing_endpoints(self):
        r=self.sample();a=price_diag(r,'S',('J','R'),'L');self.assertEqual(a['sum_d2'].value,Q(1,4))
        self.assertEqual(a['MSE_price'].value,Q(1,16))
    def test_forbidden_pair(self):
        with self.assertRaises(ValueError):price_diag(self.sample(),'S',('E','L'),'R')
    def test_feature_missing_name_NA(self):
        self.assertEqual(feature_diag([])['reason'],'missing_feature_name');self.assertEqual(feature_diag([])['n'],0)

if __name__=='__main__':unittest.main()
