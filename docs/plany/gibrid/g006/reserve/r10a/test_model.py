"""Synthetic only. No call to approved real table loader."""
import math
from unittest import TestCase
from unittest.mock import patch
import numpy as np
import pandas as pd
import model as m
import metrics
import inputs


def fixture(n=90,name='AFLT'):
    dates=pd.bdate_range('2014-06-09',periods=n)
    y=np.array([.0001*(1+.4*math.sin(j)) for j in range(n)])
    raw=pd.DataFrame(dict(ticker=name,date=dates,rv=y))
    rows=[]
    for k,date in enumerate(dates):
        rows.extend([dict(timestamp=date+pd.Timedelta(hours=10),open=100.,close=100*math.exp(.001*(1+k%2))),dict(timestamp=date+pd.Timedelta(hours=18),open=100.,close=100*math.exp(.003 if k%12<6 else .0001))])
    bars=pd.DataFrame(rows);daily=m.daily_energy(bars)
    return raw,bars,m.history(name,raw,daily)


class ModelTests(TestCase):
    def test_prefix_exact_and_fallbacks(self):
        rng=np.random.default_rng(998);a=rng.lognormal(size=100);acc=m.PrefixSum()
        for k,x in enumerate(a):acc.add(x);self.assertEqual(acc.value(),math.fsum(a[:k+1]))
        raw,bars,h=fixture(70)
        q=m.query(h,[h.dates[0]],1).iloc[0]
        for width in m.EXPERTS:self.assertEqual(q[f'E{width}'],1e-4);self.assertEqual(q[f'E{width}_back'],2)
        for width in m.EXPERTS:
            a=m.query(h,[h.dates[width]],1).iloc[0];self.assertEqual(a[f'E{width}_back'],0);self.assertEqual(a[f'E{width}'],math.fsum(h.y[:width])/width)
        raw.rv=0.;z=m.history('AFLT',raw,m.daily_energy(bars));self.assertTrue((z.exps==1e-4).all());self.assertTrue((z.backs==2).all())
        raw.rv=1.;raw.loc[2,'rv']=np.nan;z=m.history('AFLT',raw,m.daily_energy(bars));self.assertEqual(z.backs[5,0],1)

    def test_energy_boundary_and_reasons(self):
        date=pd.Timestamp('2014-06-09');t=pd.DataFrame(dict(timestamp=[date+pd.Timedelta(hours=v,minutes=w) for v,w in [(9,50),(10,0),(18,0),(18,20),(18,30)]],open=100.,close=[1.,101.,102.,103.,1.]))
        a=m.daily_energy(t).iloc[0];v=[math.log(c/100)**2 for c in (101.,102.,103.)];self.assertEqual(a.total,math.fsum(v));self.assertEqual(a.late,math.fsum(v[1:]));self.assertEqual(a.M,0)
        self.assertEqual(m.daily_energy(t.iloc[:2]).iloc[0].reason,'no_late')
        t.close=100.;self.assertEqual(m.daily_energy(t).iloc[0].reason,'zero')
        t.loc[2,'close']=0.;self.assertEqual(m.daily_energy(t).iloc[0].reason,'invalid')
        raw,bars,h=fixture();daily=m.daily_energy(bars).drop(h.dates[4]);z=m.history('AFLT',raw,daily);self.assertEqual(z.measured.iloc[4].reason,'no_day')

    def test_exact_half_decimal_and_units(self):
        d=pd.Timestamp('2014-06-09');q=pd.DataFrame(dict(timestamp=[d+pd.Timedelta(hours=10),d+pd.Timedelta(hours=18)],open=100.,close=[101.,101.]))
        a=m.daily_energy(q).iloc[0];self.assertEqual(a.e,.5);self.assertEqual(a.Z,0);self.assertEqual(a.z_precision,80)
        q.loc[1,'close']=np.nextafter(101.,np.inf);self.assertEqual(m.daily_energy(q).iloc[0].Z,1)
        q.loc[1,'close']=np.nextafter(101.,-np.inf);self.assertEqual(m.daily_energy(q).iloc[0].Z,0)
        q[['open','close']]*=32.;b=m.daily_energy(q).iloc[0];self.assertEqual(b.Z,0)
        q[['open','close']]=100.;self.assertEqual(m.daily_energy(q).iloc[0].reason,'zero')

    def test_five_and_shift_no_compression(self):
        raw,bars,h=fixture(50);daily=m.daily_energy(bars);daily.M=0;daily.Z=0
        z=m.history('AFLT',raw,daily)
        self.assertTrue(np.isnan(z.R[:4]).all());self.assertEqual(z.R[4],1);self.assertFalse(z.support[:26].any());self.assertTrue(z.support[26])
        a=m.query(z,[z.dates[27]],22).iloc[0];self.assertEqual(a.support,1)
        daily.loc[z.dates[5],['M','Z','reason']]=[1,0,'zero'];z=m.history('AFLT',raw,daily)
        self.assertTrue(np.isnan(z.R[5:10]).all());self.assertEqual(z.R[10],1)
        daily.M=0;daily.Z=np.arange(50)%2;z=m.history('AFLT',raw,daily);self.assertTrue((z.R[4:]==0).all())

    def test_physical_prefix_and_unknown_future(self):
        raw,bars,h=fixture(90);cut=h.dates[70];query=m.query(h,[cut],22)
        raw2=raw[raw.date<cut].copy();bars2=bars[bars.timestamp<cut].copy();p=m.history('AFLT',raw2,m.daily_energy(bars2));pd.testing.assert_frame_equal(query,m.query(p,[cut],22))
        changed=raw.copy();changed.loc[changed.date>=cut,'rv']=999.;b=bars.copy();b.loc[b.timestamp>=cut,'close']*=900.
        z=m.history('AFLT',changed,m.daily_energy(b));pd.testing.assert_frame_equal(query,m.query(z,[cut],22))
        for horizon in m.H:
            a,n=m.training(h,cut,horizon);c,n2=m.training(z,cut,horizon);self.assertEqual(n,n2)
            for k in a:
                self.assertEqual(a[k]['index'],c[k]['index']);np.testing.assert_array_equal(a[k]['s'],c[k]['s']);np.testing.assert_array_equal(a[k]['q'],c[k]['q'])

    def test_zero_scores_and_counterexample_constant_shrink(self):
        f=np.array([[1.,2.,3.],[2.,2.,2.]]);x=m.relative_scores(np.array([0.,0.]),f);np.testing.assert_array_equal(x[:,1],0.);np.testing.assert_allclose(x[0],np.log(f[0]/2))
        scores=np.column_stack([np.r_[np.full(22,-.5),np.full(22,3.5)],np.zeros(44),np.full(44,10.)])
        q=pd.DataFrame(dict(M=np.r_[np.zeros(22,int),np.ones(22,int)],Z=0,R=np.nan,P=np.nan,support=0),index=range(44))
        p=m.fit_scores(scores,q);self.assertEqual(p[()]['q'][0],1.);self.assertEqual(p[(0,)]['q'][0],.25);self.assertEqual(p[(0,0)]['q'][0],-.125);self.assertEqual(p[(0,)]['index'],1);self.assertEqual(p[(0,0)]['index'],0)
        cold=m.fit_scores(scores[:21],q.iloc[:21]);self.assertTrue(all(v['index']==1 for v in cold.values()))

    def test_fallbacks_p_equals_r_and_label_reassignment(self):
        raw,bars,h=fixture();features=m.query(h,h.dates,1);params,n=m.training(h,h.dates[-1],1);q=m.predict(features,params)
        no=features.copy();no.support=0;v=m.predict(no,params);np.testing.assert_array_equal(v.C,v.B);np.testing.assert_array_equal(v.V,v.B)
        same=features.copy();same.P=same.R;same.support=same.R.notna().astype(int)
        ss=m.relative_scores(np.maximum(h.y,.001),same[['E5','E22','E63']].to_numpy());p=m.fit_scores(ss,same);z=m.predict(same,p);np.testing.assert_array_equal(z.C,z.V)
        a=m.fit_scores(ss,same);renamed=same.copy();renamed.Z=1-renamed.Z;b=m.fit_scores(ss,renamed)
        np.testing.assert_array_equal(m.predict(same,a).B,m.predict(renamed,b).B)

    def test_irao_target_not_removed_from_evaluation(self):
        dates=pd.bdate_range('2014-12-01',periods=60);raw,bars,h=fixture(60,'IRAO');raw.date=dates;bars.timestamp+=dates[0]-h.dates[0]
        z=m.history('IRAO',raw,m.daily_energy(bars));bad=z.dates.get_loc(m.BAD)
        self.assertEqual(z.measured.iloc[bad].M,1);self.assertEqual(z.backs[bad+1,0],1)
        _,count=m.training(z,z.dates[-1],1);valid=(z.dates[1:]<z.dates[-1])&(z.dates[1:]!=m.BAD);self.assertEqual(count,int(valid.sum()))
        q=m.query(z,z.dates,1);out=m.attach_labels(z,q,1,dates[0],dates[-1]);self.assertEqual(int(out.tp.eq(m.BAD).sum()),1)
        short_raw=raw[raw.date<m.BAD].copy();short=m.history('IRAO',short_raw,m.daily_energy(bars[bars.timestamp<m.BAD]));pd.testing.assert_frame_equal(m.query(z,[m.BAD],1),m.query(short,[m.BAD],1))

    def test_metrics_identity_unequal_papers_subsets_and_exact_zero(self):
        rows=[]
        for i,name in enumerate(m.TICKERS):
            for j in range(3+i%2):rows.append(dict(ticker=name,t=pd.Timestamp('2016-01-01')+pd.Timedelta(days=j),tp=pd.Timestamp('2016-01-02')+pd.Timedelta(days=j),Y=.001*(1+i+j),P0=.002*(1+j),A=.003*(1+j),P0_idx=22,A_idx=5))
        f=pd.DataFrame(rows);w,keep=metrics.weights(f);r=metrics.risk(f,'A',w);self.assertAlmostEqual(r['m17'],r['day']+r['within'],places=12)
        total=metrics.contrast(f,'A','P0',w);parts=[metrics.contrast(f,'A','P0',w,f.ticker.eq(n).to_numpy())['m17'] for n in m.TICKERS];self.assertAlmostEqual(math.fsum(parts),total['m17'],places=12)
        f.A=f.P0;f.A_idx=5;z=metrics.contrast(f,'A','P0',w);self.assertEqual(z['m17'],0.);self.assertEqual(z['within'],0.);self.assertEqual(z['changed'],0);self.assertGreater(z['idx'],0)

    def test_gate_before_io_and_empty_training(self):
        with patch.object(pd,'read_parquet',side_effect=AssertionError('Must not reachIO')):
            with self.assertRaises(PermissionError):inputs.load('2016-12-31',False)
            with self.assertRaises(ValueError):inputs.load('2019-12-31',True)
        raw,bars,h=fixture(4);p,n=m.training(h,pd.Timestamp('2014-06-10'),22);self.assertEqual(n,0);self.assertTrue(all(v['index']==1 for v in p.values()))

    def test_registered_roster_and_empty_scored_block(self):
        import pipeline
        r=pipeline.roster();self.assertEqual(len(r),1200);self.assertEqual(r.attempts.sum(),432)
        self.assertFalse(r.duplicated(['branch','block','h','kind','rule','ticker','month']).any())
        f=pd.DataFrame(dict(ticker=['AFLT'],Y=[0.],tp=[pd.NaT],t=[pd.Timestamp('2016-01-01')],A=[1.]))
        w,k=metrics.weights(f);self.assertEqual(w.sum(),0.);self.assertEqual(metrics.risk(f,'A',w)['status'],'empty')

    def test_singleton_within_is_exact_zero(self):
        rows=[]
        for i,name in enumerate(m.TICKERS):
            rows.append(dict(ticker=name,t=pd.Timestamp('2016-01-01')+pd.Timedelta(days=i),tp=pd.Timestamp('2016-01-02')+pd.Timedelta(days=i),Y=.123*(i+1),P0=.17*(i+2),A=.003*(i+1),P0_idx=22,A_idx=5))
        f=pd.DataFrame(rows);w,_=metrics.weights(f)
        for rule in ['A','P0']:
            r=metrics.risk(f,rule,w);self.assertEqual(r['within'],0.);self.assertEqual(r['day'],r['m17'])
        x=metrics.contrast(f,'A','P0',w);self.assertEqual(x['within'],0.);self.assertEqual(x['sign_within'],0)
        from decimal import localcontext
        with localcontext() as c:
            c.prec=80;r=metrics.decimal_risk(f,'A',w,w>0);self.assertEqual(r[2],0);self.assertEqual(r[0],r[1])
