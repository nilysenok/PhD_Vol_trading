import unittest
import krug534 as m
from krug534 import np,pd
from test_krug528 import sample


def synthetic(days=85):
    raw=sample(days)[['ticker','date','rv']]
    raw['P5']=0.
    raw['P63']=0.
    pp={}
    rng=np.random.default_rng(42)
    for name,i in raw.groupby('ticker').indices.items():
        g=rng.normal(size=(days,50))*.003
        g[0]=np.nan
        pp[name]=g
        raw.loc[i,'P22']=np.abs(g).mean(axis=1)
        raw.loc[i,'elapsed']=rng.integers(0,4,days).astype(float)
    return raw,pp


def install(raw,pp):
    m.PROFILES[id(raw)]=pp
    m.CLOCKS[id(raw)]=m.group_features(raw,pp)


class Tests(unittest.TestCase):
    def test_completed_calendar_and_exclusion(self):
        raw,pp=synthetic()
        a=m.group_features(raw,pp)
        name=m.TICKERS[0]
        pp[name][2:]*=-1
        b=m.group_features(raw,pp)
        np.testing.assert_array_equal(a.loc[a.ticker.eq(name),'direction'],b.loc[b.ticker.eq(name),'direction'])
        self.assertTrue(a[m.COLS].notna().all(axis=1).any())
        self.assertTrue(a.source_e.lt(a.date)[a.direction.notna()].all())
        day=raw.date.unique()[50]
        keep=~(raw.ticker.eq(name)&raw.date.eq(day))
        smaller={k:(np.delete(v,50,axis=0) if k==name else v) for k,v in pp.items()}
        small=raw.loc[keep]
        c=m.group_features(small,smaller)
        # Missing d is itself unavailable; the next e also fails agreement.
        for date in (pd.Timestamp(day),pd.Timestamp(day)+pd.Timedelta(days=1)):
            self.assertTrue(c.loc[c.date.eq(date),m.COLS].isna().all().all())
        install(small,smaller)
        query=pd.DataFrame(dict(ticker=m.TICKERS,date=pd.Timestamp(day)+pd.Timedelta(days=1),h=1))
        attached=m.attach(small,m.control.features(small,query))
        self.assertTrue(attached[m.COLS].isna().all().all())
        self.assertTrue(attached.source_d.eq(day).all())

    def test_lead_equation(self):
        raw,pp=synthetic(45)
        out=m.group_features(raw,pp)
        times=sorted(raw.date.unique())
        name=m.TICKERS[0];others=m.TICKERS[1:]
        sums=np.zeros(16);squares=np.zeros(16)
        previous=None
        for date in times:
            i=times.index(date)
            if i<1:continue
            us={k:float((pp[k][i]/np.abs(pp[k][i]).mean()).mean()) for k in m.TICKERS}
            avg=sum(us[k] for k in others)/16
            d=np.array([us[k]-avg for k in others])
            y=us[name]-avg
            if previous is not None:
                sums+=previous*y;squares+=previous**2
            l=sums/(22+squares)
            expected=np.sum(l*d)/(1+np.sum(abs(l)))
            actual=out.loc[out.ticker.eq(name)&out.date.eq(date),'lead'].item()
            self.assertAlmostEqual(actual,expected,places=14)
            previous=d

    def test_current_presence_and_duplicate_requests(self):
        raw,pp=synthetic(65)
        date=pd.Timestamp(raw.date.unique()[50]);who=m.TICKERS[0]
        def request(r,g):
            install(r,g)
            q=pd.DataFrame(dict(ticker=m.TICKERS,date=date,h=1))
            return m.attach(r,m.control.features(r,q))
        whole=request(raw,pp)
        small=raw.loc[~(raw.ticker.eq(who)&raw.date.eq(date))]
        reduced={k:(np.delete(v,50,axis=0) if k==who else v) for k,v in pp.items()}
        missing=request(small,reduced)
        columns=['breadth',*m.COLS,'source_d','source_e']
        pd.testing.assert_frame_equal(whole[columns],missing[columns],check_exact=True)
        q=pd.DataFrame(dict(ticker=[who,who],date=[date,date],h=[1,22]))
        double=m.attach(raw,m.control.features(raw,q))
        np.testing.assert_array_equal(double[m.COLS].iloc[0],double[m.COLS].iloc[1])

    def test_zero_and_alignment(self):
        raw,pp=synthetic(40)
        for k,g in pp.items():g[1:]=0.
        raw.P22=0.
        out=m.group_features(raw,pp)
        np.testing.assert_array_equal(out.loc[out.direction.notna(),m.COLS],0.)
        # Concentrating all L1 mass at a single coordinate gives max alignment=1.
        for k,g in pp.items():g[1:]=0.;g[1:,0]=.5
        raw.loc[raw.date.gt(raw.date.min()),'P22']=.01
        out=m.group_features(raw,pp)
        np.testing.assert_allclose(out.loc[out.alignment.notna(),'alignment'],1.,rtol=0,atol=1e-14)

    def test_profile_sign_and_gaps(self):
        dates=pd.date_range('2014-01-01',periods=3)
        rows=[]
        for d in dates:
            for j in range(51):rows.append(dict(timestamp=d+pd.Timedelta(minutes=600+10*j),open=1.,close=1.,low=1.,high=1.,volume=float((j+1) if d==dates[0] else (51-j))))
        bars=pd.DataFrame(rows)
        a=m.profiles(bars,dates)
        swapped=bars.copy()
        for j in range(51):
            x=bars.loc[bars.timestamp.eq(dates[1]+pd.Timedelta(minutes=600+10*j)),'volume'].item()
            y=bars.loc[bars.timestamp.eq(dates[0]+pd.Timedelta(minutes=600+10*j)),'volume'].item()
            swapped.loc[swapped.timestamp.eq(dates[0]+pd.Timedelta(minutes=600+10*j)),'volume']=x
            swapped.loc[swapped.timestamp.eq(dates[1]+pd.Timedelta(minutes=600+10*j)),'volume']=y
        np.testing.assert_allclose(a[1],-m.profiles(swapped,dates)[1],rtol=1e-12,atol=1e-14)
        scaled=bars.copy();scaled[['open','close','low','high']]*=8.;scaled.volume*=32.
        np.testing.assert_array_equal(a,m.profiles(scaled,dates))
        missing=bars.loc[~bars.timestamp.dt.normalize().eq(dates[1])]
        self.assertTrue(np.isnan(m.profiles(missing,dates)[1:]).all())

    def test_ridge(self):
        rng=np.random.default_rng(82)
        W=rng.normal(size=(45,3));s=rng.normal(size=45)
        a=m.estimate(W,s,np.ones(45))
        centered=W-W.mean(axis=0)
        z=s-s.mean()-centered@a[5:8]
        np.testing.assert_allclose(centered.T@z,22*a[5:8],rtol=1e-12,atol=1e-14)
        np.testing.assert_array_equal(m.estimate(W[:0],s[:0],s[:0]),np.zeros(9))
        a=m.estimate(np.ones((40,3)),np.ones(40),np.ones(40))
        np.testing.assert_array_equal(a[5:],0.)

    def test_causality_and_maturity(self):
        raw,pp=synthetic()
        cut=raw.date.max()
        def run(x,g):
            install(x,g)
            p=m.attach(x,m.control.pairs(x))
            model=m.fit(p,cut)
            q=m.attach(x,m.control.features(x,pd.DataFrame(dict(ticker=m.TICKERS,date=cut,h=1))))
            V,C,D,ok,change=m.predict(q,model)
            ref=m.prior.prior.predict(q,model[0])[0][:,1]
            np.testing.assert_array_equal(C,ref)
            for h in m.H:
                for i,name in enumerate(m.TICKERS):
                    use=p.tp.lt(cut)&p.h.eq(h)&p.B.gt(0)&p.ticker.eq(name)&np.isfinite(p.direction)
                    self.assertEqual(model[2][m.H.index(h),i,0,0],use.sum())
            return V
        v=run(raw,pp)
        short={k:g[:-1] for k,g in pp.items()}
        np.testing.assert_allclose(v,run(raw.loc[raw.date.lt(cut)],short),rtol=1e-12,atol=1e-14)
        raw.loc[raw.date.ge(cut),['rv','P22']]=999.
        for k,g in pp.items():g[-1]=999.
        np.testing.assert_array_equal(v,run(raw,pp))


if __name__=='__main__':unittest.main(verbosity=2)
