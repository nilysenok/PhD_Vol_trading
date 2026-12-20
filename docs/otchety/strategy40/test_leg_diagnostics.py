"""Only invented daily contributions, dates and event strings."""
import unittest
import numpy as np
from audit_legs import joint, payments, check_sums


class Legs(unittest.TestCase):
    def test_index_only(self):
        from science.S2.ay_independent import _daily
        x=np.array([10.])
        a=(np.array(['2018-01-03T11:10'],dtype='datetime64[ns]'),x+1,x,x-1)
        with self.assertRaises(ValueError):
            _daily(a)
        self.assertEqual(_daily(a,index_close_only=True).close[0],9.)
        for bad in (x*0,x*np.nan,-x):
            with self.assertRaises(ValueError):
                _daily((*a[:3],bad),index_close_only=True)

    def test_joint(self):
        a=np.array([1.,-2.,-3.,3.,1e-10])
        b=np.array([0.,-5.,1.,3.,1.])
        c=joint(a,b,a+b)
        self.assertEqual(c['shared'],[3,-2.,-1.,-3.])
        self.assertEqual(c['loss'],[1,-2.,-5.,-7.])
        self.assertEqual(c['offset'],[1,-3.,1.,-2.])
        self.assertEqual((c['ay_only'][0],c['bf_only'][0]),(1,1))
        with self.assertRaises(ValueError):
            joint(a,b,a+b+.01)

    def test_events(self):
        s=b'ticker,last_cum_date,record_date,godna_korr,dps_v_cenah\n'
        r=payments(s+b'LKOH,2020-06-08,2020-06-10,1,50\nLKOH,2021-06-08,2021-06-10,0,500\n')
        self.assertEqual(r['LKOH'],[('2020-06-08',50.)])
        with self.assertRaises(ValueError):
            payments(s+b'LKOH,2021-12-29,2022-01-03,1,50\n')

    def test_leave_out(self):
        years=np.arange(2015,2022)
        net=np.arange(7.)
        expected=dict(net=21.,without20=16.,without3=6.,active=6,year=dict(zip(map(str,years),net)))
        self.assertEqual(check_sums(net,years,expected),0.)
        with self.assertRaises(ValueError):
            check_sums(net[::-1],years,expected)


if __name__=='__main__':
    unittest.main()
