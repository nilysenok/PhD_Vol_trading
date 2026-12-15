import unittest
from unittest.mock import patch
import krug557 as m
from krug557 import pd,np
from krug547 import derivatives

def fixture(days=90):
 dates=pd.bdate_range('2015-01-01',periods=days);raw=[];profiles={}
 for j,name in enumerate(m.TICKERS):
  raw.extend(dict(date=d,ticker=name,rv=1+.1*np.sin(i+j),O=.1,I=.9) for i,d in enumerate(dates))
  profiles[name]=pd.DataFrame(dict(price=100*np.exp(np.arange(days)*(.001+j*.0001)),T=100.,Uc=.2,Ec=.3,rc=.01+j*.001),index=dates)
 raw=pd.DataFrame(raw);m.setup(raw,profiles);return raw,profiles

def brute(axis,h,t):
 pairs=[(axis[j-h],axis[j],(axis[j]-axis[j-h]).days,(axis[j]-axis[j-1]).days) for j in range(h,len(axis)) if axis[j]<t]
 if not pairs:return np.full(4,np.nan)
 same=[p for p in pairs if p[0].weekday()==t.weekday()]
 def P(fun):return (sum(fun(p) for p in same)+np.mean([fun(p) for p in pairs]))/(1+len(same))
 return [P(lambda r:m.boundary([t+pd.Timedelta(days=r[2])])[0]),P(lambda r:m.boundary([t+pd.Timedelta(days=r[2])])[0]*((t+pd.Timedelta(days=r[2])).to_period('M')==t.to_period('M'))),P(lambda r:r[3]),np.mean([m.boundary([p[1]])[0] for p in pairs])]

class Checks(unittest.TestCase):
 def test_calendar_brute_and_future(self):
  axis=pd.bdate_range('2015-01-01','2016-03-10').delete([4,8,29,60])
  queries=pd.to_datetime(['2015-01-01','2015-02-28','2015-12-31','2016-01-02','2016-02-29'])
  for h in m.H:
   x=m.calendar_features(axis,h,queries)
   for i,t in enumerate(queries):np.testing.assert_allclose(x.iloc[i][['p','p0','Pg','f0']].to_numpy(float),brute(axis,h,t),rtol=1e-12,atol=1e-14)
   cut=pd.Timestamp('2016-01-02');a=m.calendar_features(axis,h,[cut]);b=m.calendar_features(axis[axis<cut],h,[cut]);pd.testing.assert_frame_equal(a,b)
   altered=axis[axis<cut].append(pd.to_datetime(['2017-01-02','2018-03-07']))
   pd.testing.assert_frame_equal(a,m.calendar_features(altered,h,[cut]))
  c=m.calendar_features(axis,1,[pd.Timestamp('2015-02-28')]).iloc[0];self.assertEqual(c.b,pd.Timestamp('2015-03-02'))
  np.testing.assert_array_equal(m.boundary(pd.to_datetime(['2016-02-29','2015-02-27','2015-02-28'])),[1,1,0])
  np.testing.assert_array_equal(m.boundary(pd.to_datetime(['2016-02-22','2015-02-20']),True),[1,1])

 def test_daily_boundaries_and_partial_grid(self):
  time=pd.to_datetime(['2015-01-02 09:50','2015-01-02 10:00','2015-01-02 18:00','2015-01-02 18:10','2015-01-02 18:20','2015-01-02 18:30'])
  t=pd.DataFrame(dict(timestamp=time,open=100.,high=110.,low=90.,close=[1.,101.,102.,103.,104.,1.],volume=1.))
  a=m.daily(t).iloc[0];self.assertEqual(a.price,104.);self.assertEqual(a['T'],410.);self.assertAlmostEqual(a.Uc,309/410)
  r=np.log(np.array([101.,102.,103.,104.])/100);self.assertAlmostEqual(a.Ec,np.sum(r[1:]**2)/np.sum(r**2));self.assertAlmostEqual(a.rc,np.sum(r[1:]))
  b=m.daily(t.iloc[:2]).iloc[0];self.assertTrue(np.isnan(b.Uc));self.assertTrue(np.isnan(b.Ec));self.assertTrue(np.isnan(b.rc))
  t.volume=0.;self.assertTrue(np.isnan(m.daily(t).iloc[0].Uc))

 def test_drift_common_prices_and_prefix(self):
  raw,p=fixture();t=pd.Timestamp('2015-03-15');a=m.drift(raw,[t]);self.assertTrue(a.a.eq(1).all());self.assertAlmostEqual(a.x.sum(),0.,places=12)
  c=m.RAW[id(raw)]['common'];i=c.index.searchsorted(t.to_period('M').start_time)-1;j=c.index.searchsorted(t)-1;r=np.log(c.iloc[j]/c.iloc[i]);self.assertAlmostEqual(a.x.iloc[0],r.iloc[0]-r.iloc[1:].mean());self.assertEqual(a.l.iloc[0],(c.index[j]-c.index[i]).days)
  self.assertTrue(m.drift(raw,[pd.Timestamp('2015-03-01')]).a.eq(0).all())
  trimmed=raw[raw.date<t].copy();m.setup(trimmed,{n:q[q.index<t] for n,q in p.items()});pd.testing.assert_frame_equal(a,m.drift(trimmed,[t]))
  for n in p:p[n].loc[p[n].index>=t,'price']*=100.
  m.setup(raw,p);pd.testing.assert_frame_equal(a,m.drift(raw,[t]))
  context=m.RAW[id(raw)];context['common'].loc[pd.Timestamp('2014-12-31')]=context['common'].iloc[0].to_numpy()/1.01;context['common']=context['common'].sort_index()
  context['axes']['IRAO']=context['axes']['IRAO'][context['axes']['IRAO']!=m.BAD]
  self.assertTrue(m.drift(raw,[pd.Timestamp('2015-01-25')]).a.eq(1).all())
  context['axes']['IRAO']=pd.DatetimeIndex([m.BAD]);self.assertTrue(m.drift(raw,[pd.Timestamp('2015-01-25')]).a.eq(0).all())

 def test_training_duplicates_and_KKT(self):
  rng=np.random.default_rng(42);v=rng.normal(size=(130,6));v[:,2]=v[:,0];v[:,3]=3.;v[:,5]=v[:,1]
  par,center,duplicate,X=m.normalize(v);np.testing.assert_array_equal(duplicate,[False,False,True,True,False,True]);self.assertFalse(X[:,[3,4,6]].any())
  changed=v.copy();changed[:,2]=999.;changed[:,3]=987.;self.assertFalse(m.design(changed,par,duplicate)[:,[2,3,5]].any())
  y=rng.exponential(size=len(v));b,pg=m.optimize(X,y,np.ones(len(y)));self.assertLess(pg,1e-9);self.assertTrue((abs(b)<=1).all());np.testing.assert_array_equal(b[[3,4,6]],0.)
  u=rng.normal(size=X.shape[1])/10;g=derivatives(X,y,np.ones(len(y)),u)[1];numeric=[(derivatives(X,y,np.ones(len(y)),u+d)[0]-derivatives(X,y,np.ones(len(y)),u-d)[0])/2e-6 for d in 1e-6*np.eye(len(u))];np.testing.assert_allclose(g,numeric,atol=1e-7)
  self.assertEqual(len(m.model_columns('P63'))+1,33);self.assertNotIn('q',m.model_columns('V5'))

 def test_attach_calendar_independent_of_future_target(self):
  raw,p=fixture();t=pd.Timestamp('2015-03-15');query=pd.DataFrame(dict(ticker=m.TICKERS,date=t,h=22,B=1.))
  x=m.append(raw,query);self.assertTrue(np.isfinite(x[m.FEATURES]).all().all())
  truncated=raw[raw.date<t].copy();m.setup(truncated,{n:q[q.index<t] for n,q in p.items()});y=m.append(truncated,query);pd.testing.assert_frame_equal(x,y)
  changed=raw.copy();changed.loc[changed.date>=t,'rv']=1e10;m.setup(changed,p);pd.testing.assert_frame_equal(x,m.append(changed,query))
  z=m.append(raw,query.assign(B=np.nan));self.assertTrue(z.logB.isna().all());np.testing.assert_array_equal(x.x,z.x);np.testing.assert_array_equal(x.p,z.p)

 def test_fit_only_mature_and_future_query_target_is_unused(self):
  rng=np.random.default_rng(815);n=110;dates=pd.bdate_range('2015-01-01',periods=n);cut=dates[80]
  p=pd.DataFrame(rng.normal(size=(n,len(m.FEATURES))),columns=m.FEATURES)
  p=p.assign(date=dates,tp=dates+pd.Timedelta(days=5),ticker=m.TICKERS[0],h=1,B=1.,rv=rng.exponential(size=n))
  p.loc[3,'rv']=0.
  with patch.object(m.earlier,'legacy_fit',lambda p,c:None),patch.object(m.earlier,'controls',lambda q,l:(np.ones(len(q)),np.full(len(q),2.))):
   a=m.fit(p,cut);changed=p.copy();changed.loc[changed.tp.ge(cut),['rv',*m.FEATURES]]=1e10;b=m.fit(changed,cut)
   z=m.fit(p[p.date.lt(cut)].copy(),cut)
   key=1,m.TICKERS[0]
   self.assertEqual(a[2][key],int(p.tp.lt(cut).sum()))
   for name in m.PLANS:
    for i in range(4):np.testing.assert_array_equal(a[1][key][0][name][i],b[1][key][0][name][i]);np.testing.assert_array_equal(a[1][key][0][name][i],z[1][key][0][name][i])
   query=p.iloc[-4:].copy();expected=m.decide(query,a)[0];query.rv=999.;np.testing.assert_array_equal(expected,m.decide(query,a)[0])
   query.loc[:,m.W[0]]=np.nan;out=m.decide(query,a);np.testing.assert_array_equal(out[0],np.full((4,3),2.));self.assertFalse(out[-1].any())

if __name__=='__main__':unittest.main(verbosity=2)
