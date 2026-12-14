"""Synthetic tests only, independent K515 verification."""
import unittest
import numpy as np
import pandas as pd
import krug512 as check


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(600,1101,10)
        self.r=np.ones((51,17))

    def test_exact_split(self):
        np.testing.assert_allclose(check.shares(self.r,self.t)[0],[1,25/51,26/51,0],atol=1e-14)
        self.r[:,0]=self.t==850
        s,e,l,k=check.shares(self.r,self.t)[0]
        self.assertEqual(e,0)
        self.assertAlmostEqual(l,1/26)

    def test_lag_and_gap(self):
        self.r[:]=0
        self.r[3,1:]=1
        self.r[4,0]=1
        self.assertEqual(check.shares(self.r,self.t)[0,3],1)
        self.assertEqual(check.shares(self.r[:-1],self.t[:-1]+10*(self.t[:-1]>=640))[0,3],0)

    def test_anti_causal(self):
        self.r[:]=0
        self.r[4,1:]=1
        self.r[3,0]=1
        self.assertEqual(check.shares(self.r,self.t)[0,3],0)

    def test_weak_residual(self):
        self.r[:,1:]=0
        self.r[-2,1:]=1e-7
        self.r[-1,1:]=1
        self.r[:,0]=0
        self.r[-2,0]=1
        self.assertEqual(check.shares(self.r,self.t)[0,3],0)
        self.r[-2,1:]=1e-4
        self.assertGreater(check.shares(self.r,self.t)[0,3],0.99)

    def test_zero_market(self):
        self.r[:,1::2]=-1
        np.testing.assert_array_equal(check.shares(self.r,self.t)[0],np.zeros(4))
        self.r[:,0]=0
        self.assertIsNone(check.shares(self.r,self.t))

    def test_no_overnight(self):
        times=pd.date_range('2015-03-01 10:00',periods=51,freq='10min')
        frames=[]
        for i in range(2):
            a=np.zeros_like(self.r)
            a[-1,1:]=1
            a[0,0]=1
            p=pd.DataFrame(a,columns=check.bars.bars.TICKERS,index=times+pd.Timedelta(days=i))
            frames.append(p.rename_axis('timestamp').reset_index().melt('timestamp',var_name='ticker',value_name='r'))
        actual=check.daily(pd.concat(frames))
        np.testing.assert_array_equal(actual.k.to_numpy(),0)
        self.assertEqual(len(actual),34)

    def test_off_grid_and_duplicates(self):
        with self.assertRaises(AssertionError):
            check.shares(self.r,self.t+1)
        with self.assertRaises(AssertionError):
            check.shares(self.r[:23],self.t[:23])
        with self.assertRaises(AssertionError):
            check.shares(self.r,self.t*0+600)

    def test_nesting(self):
        r=np.random.default_rng(515).normal(size=self.r.shape)
        s,e,l,k=check.shares(r,self.t).T
        self.assertTrue(((e+l>=s)&(s+k<=1)&(e+l<=1)).all())
        m=r[:,1:].mean(axis=1)
        A=np.column_stack([m,np.r_[0,m[:-1]]])
        predicted=A@np.linalg.lstsq(A,r[:,0],rcond=None)[0]
        self.assertAlmostEqual(s[0]+k[0],np.sum(predicted**2)/np.sum(r[:,0]**2))

    def test_history(self):
        p=pd.DataFrame(dict(ticker='X',date=pd.date_range('2014-01-01',periods=300),
                            rv=np.arange(1.,301),e=1.,l=1.,k=0.))
        query=p.iloc[[251,252,268,292]].reset_index(drop=True)
        for h in (1,5,22):
            x,ok,seen=check.levels(p,query,np.ones(4),h)
            np.testing.assert_array_equal(ok,[0,1,1,1])
            np.testing.assert_array_equal(x[0],1)
            for i in range(1,4):
                short=p[p.date<query.date.iloc[i]]
                weight=check.prev.weights(h)
                y=short.rv.to_numpy()[-252:][::-1]
                np.testing.assert_allclose(x[i],[weight@y,(weight**2@y)/sum(weight**2),weight@y])
                altered=p.copy()
                altered.loc[altered.date>=query.date.iloc[i],'rv']=1e10
                for frame in (short,altered):
                    again=check.levels(frame,query.iloc[[i]],np.ones(1),h)
                    np.testing.assert_allclose(again[0][0],x[i],rtol=1e-13)
                    self.assertEqual(again[2][0],seen[i])


if __name__=='__main__':
    unittest.main(verbosity=2)
