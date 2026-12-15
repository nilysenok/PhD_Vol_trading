"""Synthetic independent K586 checks; no historical input reads."""
import unittest
import numpy as np
import pandas as pd
import krug583 as a

class Synthetic(unittest.TestCase):
    def source(self,n=30):
        return pd.DataFrame(dict(ticker=['TEST']*n,date=pd.date_range('2015-01-01',periods=n),rv=np.full(n,.002),jump=np.full(n,.001)))
    def bars(self,n=30):
        t=[d+pd.Timedelta(minutes=m) for d in pd.date_range('2015-01-01',periods=n) for m in (600,610,620)]
        close=np.tile([100.,101.,100.],n)
        return pd.DataFrame(dict(timestamp=t,open=close,close=close))
    def test_constant(self):
        f=a.personal_features(self.source(),self.bars());self.assertTrue(f.iloc[:21].isna().all().all());np.testing.assert_array_equal(f.iloc[22:,:6],0);self.assertEqual(f.x22.iloc[21],1)
    def test_zero(self):
        s=self.source();s[['rv','jump']]=0.;b=self.bars();b[['open','close']]=100.
        f=a.personal_features(s,b);np.testing.assert_array_equal(f.iloc[21:,:6],0)
    def test_quantization(self):
        self.assertEqual(a.quantize([.5,1.5,2.5,3.5],1),[0,2,2,4])
    def test_large_integer(self):
        n=10**30;self.assertEqual(a.shift_bit([n]*17+[n+1]*5),1);self.assertEqual(a.shift_bit([n]*22),0)
    def test_boundary(self):
        x=[0]*22;x[17]=1;self.assertEqual(a.shift_bit(x),1);x=[0]*22;x[16]=1;self.assertEqual(a.shift_bit(x),0)
    def test_remove_first(self):
        b=pd.DataFrame(dict(timestamp=pd.to_datetime(['2015-01-01 10:00','2015-01-01 10:10','2015-01-01 10:20','2015-01-02 10:00','2015-01-02 10:10']),close=[100.,120.,120.,200.,200.]))
        q=a.daily_quote(b);np.testing.assert_array_equal(q.Q,0);np.testing.assert_array_equal(q.M,[1,1]);np.testing.assert_array_equal(q.N,0)
    def test_empty_inner(self):
        b=pd.DataFrame(dict(timestamp=pd.to_datetime(['2015-01-01 10:00','2015-01-02 10:00']),close=[100.,101.]))
        q=a.daily_quote(b);self.assertEqual(q.M.iloc[0],0);self.assertEqual(q.Q.iloc[0],0)
    def test_missing_day(self):
        b=self.bars();b=b[b.timestamp.dt.normalize()!=pd.Timestamp('2015-01-20')]
        f=a.personal_features(self.source(),b);self.assertTrue(f.iloc[21:30].isna().all().all())
    def test_rv_invariant(self):
        s=self.source();f=a.personal_features(s,self.bars());s.jump=np.arange(30)*.00001;g=a.personal_features(s,self.bars());np.testing.assert_array_equal(f[['t5','t22','t63']],g[['t5','t22','t63']])
    def test_opposite_shift(self):
        s=self.source();s.loc[25:,'rv']=.003;s.loc[25:,'jump']=.0029
        f=a.personal_features(s,self.bars());self.assertEqual(f.t5.iloc[-1],1);self.assertEqual(f.x5.iloc[-1],0)
    def test_opening_reversal_and_renewal(self):
        rows=[];base=100.
        for j,d in enumerate(pd.date_range('2015-01-01',periods=30)):
            first=base*(2 if j>=25 else 1);middle=first if j>=25 else first*1.1
            for minute,price in zip((600,610,620),(first,middle,first)):
                rows.append(dict(timestamp=d+pd.Timedelta(minutes=minute),close=price,open=price))
            base=first
        bars=pd.DataFrame(rows);daily=a.origin.audit.bars(bars);src=self.source().set_index('date');src.rv=daily.rv;src.jump=0.
        f=a.personal_features(src.reset_index(),bars)
        self.assertEqual(f.t5.iloc[-1],1);self.assertEqual(f.x22.iloc[-1],0);self.assertEqual(f.x63.iloc[-1],0)
    def test_ir_delta(self):
        s=self.source(60);s.date=pd.date_range(a.BAD-pd.Timedelta(days=30),periods=60);s.ticker='IRAO'
        b=self.bars(60);b.timestamp+=s.date.iloc[0]-pd.Timestamp('2015-01-01')
        f=a.personal_features(s,b);j=s.index[s.date.eq(a.BAD)][0]
        self.assertTrue(f.iloc[j:j+22].isna().all().all());self.assertTrue(f.iloc[j+22].notna().all())
    def test_prefix_and_query(self):
        s=self.source();b=self.bars();f=a.personal_features(s,b);cut=pd.Timestamp('2015-01-25')
        g=a.personal_features(s[s.date<cut],b[b.timestamp<cut]);pd.testing.assert_frame_equal(g,f.loc[g.index])
        state={'TEST':g};q=pd.DataFrame(dict(ticker=['TEST'],date=[cut]));v=a.append(state,q);self.assertEqual(v.feature_source.iloc[0],cut-pd.Timedelta(days=1))
        changed=b.copy();changed.loc[changed.timestamp.ge(cut),'close']*=1000;h=a.personal_features(s,changed);pd.testing.assert_frame_equal(h.loc[g.index],g)
    def test_hierarchy(self):
        c=a.hierarchy([1.,2.,3.,4.],[0,0,1,1],[0,1,0,1]);self.assertTrue((c['P']['values']>0).all());self.assertGreater(c['P']['contrast'],0)
        z=a.hierarchy([0.,0.],[0,1],[0,1]);np.testing.assert_array_equal(z['P']['values'],1)
    def test_single_x(self):
        c=a.hierarchy([1.,2.,3.],[0,1,1],[1,1,1]);np.testing.assert_array_equal(c['P']['values'],c['T']['values'])
if __name__=='__main__':unittest.main()
