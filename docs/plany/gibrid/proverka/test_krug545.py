import unittest
import krug545 as m
from krug545 import np,pd
from test_krug541 import fixture


def initialize(raw,p):
    m.CLOCKS[id(raw)],stats=m.construct(raw,p)
    m.EPISODES[id(raw)]={n:a['episode'] for n,a in stats.items()}
    m.COMPOSITION[id(raw)]=m.composition_series(raw)
    q=m.composition_queries(raw,raw[['ticker','date']]);m.SPELLS[id(raw)]={}
    for name,i in q.groupby('ticker').indices.items():m.SPELLS[id(raw)][name]=m.spells(q.iloc[i].Z)


def panel(days=70):
    raw,p=fixture(days)
    for i,name in enumerate(m.TICKERS):
        use=raw.ticker.eq(name)
        O=.2+.08*np.sin(np.arange(days)*.2+i*.3)
        raw.loc[use,'O']=O;raw.loc[use,'I']=1-O
    return raw,p


class Checks(unittest.TestCase):
    def test_sums_and_broken(self):
        raw,p=panel(60);parts=m.composition_series(raw);name=m.TICKERS[0]
        one=raw[raw.ticker.eq(name)]
        O=one.O.to_numpy();R=one.rv.to_numpy()
        for k in (21,30,59):
            v=parts[name][k]
            self.assertAlmostEqual(v[0],O[k-4:k+1].sum()/R[k-4:k+1].sum()-O[k-21:k-4].sum()/R[k-21:k-4].sum())
            expected=np.array([O[k-4:k+1].sum(),(R-O)[k-4:k+1].sum(),O[k-21:k-4].sum(),(R-O)[k-21:k-4].sum()])/R[k-21:k+1].sum()
            np.testing.assert_allclose(v[1:],expected,rtol=1e-14,atol=1e-14)
            self.assertAlmostEqual(v[1:].sum(),1.)
        raw.loc[raw.ticker.eq(name)&raw.date.eq(one.date.iloc[30]),'rv']=0.
        v=m.composition_series(raw)[name]
        self.assertTrue(np.isnan(v[30:52]).all());self.assertTrue(np.isfinite(v[52]).all())

    def test_spell_counts_and_zero(self):
        z=np.array([1.,1.,1.,-1.,0.,np.nan,-1.,-1.])
        raw=pd.DataFrame(dict(ticker=m.TICKERS[0],date=pd.date_range('2014-01-01',periods=len(z))))
        m.SPELLS[id(raw)]={m.TICKERS[0]:m.spells(z)}
        q=raw.assign(Z=z);age,p=m.survival(raw,q)
        np.testing.assert_array_equal(age,[1,2,3,1,0,0,1,2])
        self.assertAlmostEqual(p[3],2/3);self.assertEqual(p[4],.5)
        self.assertAlmostEqual(p[-1],2/3)
        tiny=np.nextafter(0.,1.);_,ages,_=m.spells(np.array([-tiny,tiny,0.]))
        np.testing.assert_array_equal(ages,[1,1,0])

    def test_market_profile_and_own_exclusion(self):
        raw,p=panel();raw.O=.25;raw.I=.75;initialize(raw,p)
        t=raw.date.unique()[40];q=pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=1))
        value=m.composition_queries(raw,q);np.testing.assert_array_equal(value.Z,0.)
        source=m.COMPOSITION[id(raw)][m.TICKERS[0]].copy()
        m.COMPOSITION[id(raw)][m.TICKERS[0]][:,0]+=.1
        after=m.composition_queries(raw,q)
        self.assertEqual(value.M.iloc[0],after.M.iloc[0]);self.assertAlmostEqual(after.Z.iloc[0],.1)

    def test_prefix_and_query(self):
        raw,p=panel();initialize(raw,p);cut=raw.date.unique()[50]
        query=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=22))
        full=m.attach(raw,m.control.features(raw,query))
        short=raw[raw.date.lt(cut)].copy();pp={n:{k:a[:50] for k,a in v.items()} for n,v in p.items()};initialize(short,pp)
        limited=m.attach(short,m.control.features(short,query));pd.testing.assert_frame_equal(full,limited)
        raw.loc[raw.date.ge(cut),['O','I','rv']]=99.
        initialize(raw,p);pd.testing.assert_frame_equal(full,m.attach(raw,m.control.features(raw,query)))

    def test_model_units_zero_inner_and_maturity(self):
        raw,p=panel();initialize(raw,p);cut=raw.date.unique()[60]
        q=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        pairs=m.pairs(raw);model=m.fit(pairs,cut);v,C,U,_,_=m.predict(q,model)
        np.testing.assert_array_equal(C,m.prior.prior.predict(q,model[0])[0][:,1])
        neutral=(*model[:6],np.zeros_like(model[6]))
        nv,_,nu,_,_=m.predict(q,neutral)
        np.testing.assert_array_equal(nv,np.repeat(nu[:,None],3,axis=1))
        altered=pairs.copy();altered.loc[altered.tp.ge(cut),['rv','target_O','target_I']]=999.
        np.testing.assert_array_equal(v,m.predict(q,m.fit(altered,cut))[0])
        np.testing.assert_array_equal(v[[5,1]],m.predict(q.iloc[[5,1]],model)[0]);self.assertEqual(m.predict(q.iloc[:0],model)[0].shape,(0,3))
        for factor in (1e-6,1e6):
            scaled=raw.copy();scaled[['rv','O','I']]*=factor;initialize(scaled,p)
            qq=m.attach(scaled,m.control.features(scaled,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
            vv=m.predict(qq,m.fit(m.pairs(scaled),cut))[0]
            np.testing.assert_allclose(vv/factor,v,rtol=1e-12,atol=1e-14)
        zero=raw.copy();zero.O=zero.rv;zero.I=0.;initialize(zero,p)
        qq=m.attach(zero,m.control.features(zero,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        vv,C,U,_,_=m.predict(qq,m.fit(m.pairs(zero),cut));self.assertTrue(np.isfinite(vv).all() and (vv>0).all())

    def test_a522_first_and_covariance(self):
        times=pd.to_datetime(['2014-01-01 10:00','2014-01-01 10:10','2014-01-02 10:00','2014-01-02 10:10'])
        bars=pd.DataFrame(dict(timestamp=times,open=[100.,101.,110.,121.],close=[101.,102.,121.,120.]))
        out=m.components.audit.bars(bars)
        g=np.log(110/102);a=np.log(121/110)
        self.assertAlmostEqual(out['first'].iloc[0],0.)
        self.assertAlmostEqual(out['first'].iloc[1],(g+a)**2)
        self.assertGreater(abs(out['first'].iloc[1]-(g*g+a*a)),1e-6)
        np.testing.assert_allclose(out['first']+out.inner,out.rv,rtol=1e-14,atol=1e-14)


if __name__=='__main__':unittest.main(verbosity=2)
