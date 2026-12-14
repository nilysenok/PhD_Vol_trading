import itertools
import unittest
from unittest.mock import patch
import krug551 as m
from krug551 import np,pd
from test_krug549 import train_sample


def bars(days=2):
    op=np.full((days,51),100.)
    body=np.full((days,51),.01);body[:,26:]=.02
    cl=op*np.exp(body);cash=np.full((days,51),2.);cash[:,26:]=1.
    return op,cl,cash/cl


def sample():
    p=train_sample();p['p551']=.6;p['q551']=.4;p['L551']=.03;p['O551']=1.
    return p


class Checks(unittest.TestCase):
    def test_pairs_central_and_units(self):
        a=list(bars());out=m.half_flow(*a)
        np.testing.assert_allclose(out[:,:3],np.array([[1/3,4/5,1/45]]*2),rtol=1e-12,atol=1e-14)
        np.testing.assert_array_equal(out[:,3],1.)
        for x in a:x[:,25]*=1e7
        np.testing.assert_array_equal(m.half_flow(*a),out)
        scaled=[a[0]*17,a[1]*17,a[2]*31]
        np.testing.assert_allclose(m.half_flow(*scaled),out,rtol=1e-12,atol=1e-14)
        for x in a:x[0,np.r_[np.arange(12,25),np.arange(38,51)]]=np.nan
        self.assertTrue(np.isfinite(m.half_flow(*a)[0]).all())
        a[2][0,0]=np.nan
        self.assertTrue(np.isnan(m.half_flow(*a)[0]).all())

    def test_zero_and_incomplete_day(self):
        a=list(bars());a[2][:]=0.
        self.assertTrue(np.isnan(m.half_flow(*a)).all())
        a[2][:,0]=1.
        self.assertTrue(np.isfinite(m.half_flow(*a)).all())
        a[1][:]=a[0]
        self.assertTrue(np.isnan(m.half_flow(*a)).all())
        a=list(bars());a[2][:,0]=-1.
        self.assertTrue(np.isfinite(m.half_flow(*a)).all())

    def test_lag_and_no_fallback(self):
        date=pd.date_range('2014-01-01',periods=40);raw=pd.DataFrame(dict(ticker=m.TICKERS[0],date=date))
        profile=np.arange(160.).reshape(40,4);m.INTRA[id(raw)]={m.TICKERS[0]:profile}
        q=pd.DataFrame(dict(ticker=m.TICKERS[0],date=date[30],h=1),index=[0])
        full=m.add_profile(raw,q)
        prefix=raw[raw.date.lt(date[30])].copy();m.INTRA[id(prefix)]={m.TICKERS[0]:profile[:30]}
        pd.testing.assert_frame_equal(full,m.add_profile(prefix,q))
        profile[30:]=999.;pd.testing.assert_frame_equal(full,m.add_profile(raw,q))
        profile[29]=np.nan;self.assertTrue(m.add_profile(raw,q)[m.FIELDS551].isna().all().all())

    def test_action_and_unclipped_regression(self):
        np.testing.assert_array_equal(m.action(np.array([0.,1.,2.])),[2,0,1])
        y=np.array([.3,1.,2.]);b=m.BSTEP
        direct=(y[:,None]*np.exp(-b)-np.log(y[:,None]*np.exp(-b))-1)-(y[:,None]-np.log(y[:,None])-1)
        np.testing.assert_allclose(m.costs(y),direct,rtol=1e-12,atol=1e-14)
        values=np.ones((30,5));reg=m.ridge(values,np.zeros(30));np.testing.assert_array_equal(reg[2],0.)
        self.assertAlmostEqual(m.ridge_value(values,reg)[0],22/52)
        reg=(reg[0],reg[1],reg[2],-3.)
        np.testing.assert_array_equal(m.ridge_value(values,reg),-3.)
        np.testing.assert_array_equal(m.action(m.ridge_value(values,reg)),2)

    def test_fast_leave_one_against_explicit(self):
        rng=np.random.default_rng(774)
        for n in (1,2,19,50):
            residual=rng.normal(size=n);base=np.linspace(-.2,2.,101)
            alpha=residual.sum()/(22+n);extreme=[(residual.sum()-residual.max())/(22+n-1),(residual.sum()-residual.min())/(22+n-1)]
            fast,veto=m.stable_actions(base,alpha,extreme)
            original=m.action(base+alpha)
            allchoices=np.column_stack([m.action(base+(np.delete(residual,j).sum())/(22+n-1)) for j in range(n)])
            unstable=(allchoices!=original[:,None]).any(axis=1)
            expected=original.copy();expected[unstable]=0
            np.testing.assert_array_equal(fast,expected);np.testing.assert_array_equal(veto,unstable&(original!=0))

    def test_timing_constant_and_permutations(self):
        q=pd.DataFrame(dict(ticker=m.TICKERS[0],date=pd.date_range('2018-01-01',periods=4),h=1,rv=[.5,1.3,1.9,.8]))
        choices=np.tile(np.array([0,1,2,0])[:,None],(1,3));valid=np.ones(4,bool);F0=np.ones(4);level=np.zeros(4,int)
        rows=m.timing(q,F0,valid,choices,level)
        C=m.costs(q.rv.to_numpy());brute=np.mean([C[np.arange(4),p].mean() for p in itertools.permutations(choices[:,0])])
        for r in rows:self.assertAlmostEqual(r['placebo'],brute);self.assertEqual(r['mixed'],4)
        choices[:]=1
        for r in m.timing(q,F0,valid,choices,level):self.assertEqual(r['own'],r['placebo']);self.assertEqual(r['mixed'],0)
        valid[:]=False
        for r in m.timing(q,F0,valid,choices,level):self.assertEqual(r['own'],0.);self.assertEqual(r['placebo'],0.)

    def test_A_mask_split_and_future(self):
        p=sample();cut=pd.Timestamp('2016-01-01');tau=cut-pd.Timedelta(days=126)
        with patch.object(m.prior.earlier,'legacy_fit',lambda p,c:None):
            a=m.fit(p,cut);changed=p.copy();changed.loc[changed.date.ge(tau),'rv']*=100
            b=m.fit(changed,cut);np.testing.assert_array_equal(a[3],b[3])
            changed=p.copy();changed.loc[changed.date.lt(tau),'p551']=np.nan
            b=m.fit(changed,cut);np.testing.assert_array_equal(a[1],b[1]);np.testing.assert_array_equal(a[3],b[3])
            changed=p.copy();changed.loc[changed.tp.ge(cut),['rv','p551','q551','L551']]=999.
            b=m.fit(changed,cut);np.testing.assert_array_equal(a[3],b[3])
            for k in a[4]:
                for x,y in zip(a[4][k][1],b[4][k][1]):np.testing.assert_array_equal(x,y)
            zeros=p.copy();zeros.rv=0.
            c=m.fit(zeros,cut);np.testing.assert_array_equal(a[1],c[1]);np.testing.assert_array_equal(a[2],c[2])
            mask=p.tp.lt(tau)&p.tp.lt(cut);self.assertEqual(a[1][0,0],int(mask.sum()))
            mask=p.date.ge(tau)&p.tp.lt(cut);self.assertEqual(a[2][0,0],int(mask.sum()))

    def test_fallback_profile_and_empty_group(self):
        p=sample();cut=pd.Timestamp('2016-01-01')
        with patch.object(m.prior.earlier,'legacy_fit',lambda p,c:None),patch.object(m.prior.earlier,'controls',lambda q,l:(np.ones(len(q)),np.full(len(q),2.))):
            model=m.fit(p.iloc[:10],cut);V,D,F0,Vc,available,*_=m.decide(p.iloc[:3],model)
            np.testing.assert_array_equal(V,2.);np.testing.assert_array_equal(F0,2.);np.testing.assert_array_equal(Vc,2.);self.assertFalse(available.any())
            model=m.fit(p,cut);q=p.iloc[:3].copy();before=m.decide(q,model)[0]
            q.rv=1e20;np.testing.assert_array_equal(before,m.decide(q,model)[0])
            q[m.FIELDS551]=np.nan
            V,D,F0,Vc,available,*_=m.decide(q,model);np.testing.assert_array_equal(V,2.);self.assertFalse(available.any())
            V,*_=m.decide(p.iloc[:0],model);self.assertEqual(V.shape,(0,3))


if __name__=='__main__':unittest.main(verbosity=2)
