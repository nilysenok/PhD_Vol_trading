import unittest
import krug541 as m
from krug541 import np,pd
from test_krug528 import sample


def fixture(days=60,g=.1):
    raw=sample(days);raw.rv=1.;raw[m.prior.prior.FLOW]=1.
    profile={}
    for i,name in enumerate(m.TICKERS):
        end=100. if i==0 else 100*np.exp(.1)
        starts=np.full(days,end*np.exp(.1+(g if i==0 else 0)))
        profile[name]={'start_ok':np.ones(days,bool),'end_ok':np.ones(days,bool),
              'start_open':starts,'start_close':starts,'end_open':np.full(days,100.),'end_close':np.full(days,end),
              'body':np.full(days,0. if i==0 else .1),'flat':np.full(days,float(i==0)),'return':np.zeros(days)}
    return raw,profile


class Checks(unittest.TestCase):
    def test_strict_beta_and_J(self):
        raw,p=fixture();f,stats=m.construct(raw,p);v=f[m.TICKERS[0]];ix={n:m.FEATURES.index(n) for n in m.FEATURES}
        self.assertTrue(np.isnan(stats[m.TICKERS[0]]['J'][:23]).all())
        self.assertEqual(stats[m.TICKERS[0]]['J'][23],1.)
        self.assertEqual(v[22,ix['b']],0.);self.assertEqual(v[23,ix['b']],0.)
        self.assertGreater(v[24,ix['b']],0.)
        self.assertAlmostEqual(v[22,ix['a']],.01/1.01)
        self.assertEqual(v[22,ix['breadth']],1/22)
        self.assertEqual(v[23,ix['c']],0.)
        self.assertAlmostEqual(v[24,ix['c']],1/72)
        self.assertEqual(v[24,ix['skip']],0.)
        self.assertAlmostEqual(v[25,ix['skip']],1/90)
        self.assertTrue((v[:,ix['negative']][np.isfinite(v[:,ix['negative']])]==0).all())

    def test_common_transition_is_not_personal_response(self):
        raw,p=fixture()
        for name,a in p.items():
            a['end_close'][:]=100.
            a['end_open'][:]=100/np.exp(.1) if name!=m.TICKERS[0] else 100.
            a['start_open'][:]=200.
        values,stats=m.construct(raw,p)
        j=stats[m.TICKERS[0]]['J']
        self.assertTrue(np.isfinite(j[23:]).all())
        np.testing.assert_array_equal(j[23:],0.)
        np.testing.assert_array_equal(values[m.TICKERS[0]][22:,m.FEATURES.index('b')],0.)

    def test_exact_lags_with_gaps(self):
        q,c,skip=m.matching_history([1.,np.nan,1.,0.])
        self.assertEqual(c[2],0.)
        self.assertGreater(skip[2],0.)
        self.assertTrue(np.isnan(c[1]))
        self.assertAlmostEqual(q[2],.75)
        self.assertEqual(c[3],0.)
        q,c,skip=m.matching_history([np.nan,np.nan])
        np.testing.assert_array_equal(q,.5);self.assertTrue(np.isnan(c).all())

    def test_endpoints_and_bad(self):
        d=pd.DatetimeIndex(['2015-01-19','2015-01-20'])
        times=[t+pd.Timedelta(minutes=k) for t in d for k in (600,1100)]
        bars=pd.DataFrame(dict(timestamp=times,open=100.,close=100.,low=100.,high=100.,volume=1.))
        v=m.edges(bars,d,'IRAO');np.testing.assert_array_equal(v['end_ok'],[True,False]);np.testing.assert_array_equal(v['start_ok'],[True,False])
        bars.loc[1,'low']=101.
        self.assertFalse(m.edges(bars,d,'AFLT')['end_ok'][0])
        bars.loc[0,'volume']=0.
        self.assertFalse(m.edges(bars,d,'AFLT')['start_ok'][0])

    def test_donors_and_missing_edge(self):
        raw,p=fixture();name=m.TICKERS[0]
        for donor in m.TICKERS[1:6]:p[donor]['end_ok'][30]=False
        f,stats=m.construct(raw,p)
        self.assertFalse(stats[name]['valid'][30]);self.assertTrue(np.isnan(stats[name]['J'][31]))
        raw,p=fixture()
        p[m.TICKERS[1]]['start_ok'][31]=False
        f,stats=m.construct(raw,p)
        self.assertTrue(stats[name]['valid'][30]);self.assertTrue(np.isnan(stats[name]['J'][31]))
        # A missing donor date changes its next date: preserve donor set, do not replace it.
        raw,p=fixture();drop=(raw.ticker.eq(m.TICKERS[1])&raw.date.eq(raw.date.unique()[31]))
        raw=raw.loc[~drop]
        p[m.TICKERS[1]]={k:np.delete(v,31) for k,v in p[m.TICKERS[1]].items()}
        f,stats=m.construct(raw,p);self.assertTrue(np.isnan(stats[name]['J'][31]))

    def test_prefix_and_query(self):
        raw,p=fixture();cut=raw.date.unique()[40]
        whole,st=m.construct(raw,p)
        short=raw.loc[raw.date.lt(cut)];shortp={n:{k:v[:40] for k,v in a.items()} for n,a in p.items()}
        part,_=m.construct(short,shortp)
        for n in m.TICKERS:np.testing.assert_array_equal(whole[n][:40],part[n])
        m.CLOCKS[id(raw)]=whole;m.CLOCKS[id(short)]=part
        query=pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))
        a=m.attach(raw,m.control.features(raw,query));b=m.attach(short,m.control.features(short,query))
        pd.testing.assert_frame_equal(a,b)
        # No fallback to a previous c when last personal J is missing.
        whole[m.TICKERS[0]][39,m.FEATURES.index('c')]=np.nan
        self.assertTrue(np.isnan(m.attach(raw,m.control.features(raw,query)).c.iloc[0]))

    def test_control_and_maturity(self):
        raw,p=fixture();features,_=m.construct(raw,p);m.CLOCKS[id(raw)]=features
        cut=raw.date.max();rows=m.attach(raw,m.control.pairs(raw))
        query=m.attach(raw,m.control.features(raw,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
        model=m.fit(rows,cut);v,c,d,ok,_=m.predict(query,model)
        np.testing.assert_array_equal(c,m.prior.prior.predict(query,model[0])[0][:,1])
        rows.loc[rows.tp.ge(cut),'rv']=999.
        np.testing.assert_array_equal(v,m.predict(query,m.fit(rows,cut))[0])
        np.testing.assert_array_equal(v[[5,1]],m.predict(query.iloc[[5,1]],model)[0])
        self.assertEqual(m.predict(query.iloc[:0],model)[0].shape,(0,3))


if __name__=='__main__':unittest.main(verbosity=2)
