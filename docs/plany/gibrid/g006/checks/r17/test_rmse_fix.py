import unittest
from fractions import Fraction as Q
from decimal import Decimal,localcontext
from rmse_fix import root_interval,average_roots,metric
from timeline import NAMES

class RMSETests(unittest.TestCase):
    def test_exact_rational_roots(self):
        self.assertEqual(root_interval(Q(9,16),40),(Q(3,4),Q(3,4)))
        self.assertEqual(average_roots([Q(1),Q(4)])['value'],1.5)
    def test_mean_not_root_mean(self):
        rows=[dict(ticker=n,Y=1.,B=1.+i/16)for i,n in enumerate(NAMES)]
        a=metric(rows,'B');self.assertEqual(a['value'],.5)
        self.assertNotEqual(a['value'],float(sum((Q(i,16)**2 for i in range(17)),Q(0))/17)**.5)
    def test_unequal_histories(self):
        rows=[dict(ticker=n,Y=1.,B=2.)for n in NAMES]
        rows.append(dict(ticker=NAMES[0],Y=1.,B=1.))
        a=metric(rows,'B')
        with localcontext()as c:
            c.prec=100;value=(Decimal(16)+Decimal('.5').sqrt())/17
        self.assertLessEqual(Q(a['lo']),Q(value));self.assertGreaterEqual(Q(a['hi']),Q(value))
    def test_zero_and_scale(self):
        self.assertEqual(average_roots([Q(0)]*17)['value'],0)
        a=average_roots([Q(2),Q(3)])['value'];b=average_roots([Q(8),Q(12)])['value']
        self.assertEqual(2*a,b)
    def test_empty_name(self):
        self.assertEqual(metric([dict(ticker=NAMES[0],Y=1.,B=1.)],'B')['reason'],'empty_eval_name')

if __name__=='__main__':unittest.main()
