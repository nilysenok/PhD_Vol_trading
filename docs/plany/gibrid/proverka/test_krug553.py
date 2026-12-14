import unittest
from unittest.mock import patch
import krug553 as m
from krug553 import np,pd
from test_krug549 import train_sample,raw_sample


def training():
 p=train_sample();x=np.arange(len(p))
 p['Q0']=.3+.1*np.sin(x);p['Q1']=1.4+.3*np.cos(x)
 p['grid_d']=1.;p['grid_C']=.4;p['grid_O']=.1;p['phase_o']=1.;p['phase_m']=1.
 return p


class Checks(unittest.TestCase):
 def test_pair_identity_edges_and_zero_Q(self):
  rng=np.random.default_rng(814)
  for n in range(1,10):
   r=rng.normal(size=n);O=.3;d=O+np.sum(r*r)
   Q=m.coarse(O,r)
   for phase in (0,1):
    cross=sum(r[j]*r[j+1] for j in range(phase,n-1,2))
    self.assertAlmostEqual(Q[phase],d+2*cross)
   self.assertTrue((Q>=0).all())
  np.testing.assert_array_equal(m.coarse(0.,np.array([1.,-1.,1.,-1.])),[0.,2.])
  np.testing.assert_array_equal(m.coarse(2.,np.array([1.])),[3.,3.])
  np.testing.assert_array_equal(m.coarse(2.,np.array([1.,2.])),[11.,7.])

 def test_grid_previous_close_four_closes_and_spacing(self):
  time=pd.to_datetime(['2014-01-01 18:20','2014-01-02 11:00','2014-01-02 11:10','2014-01-02 11:20','2014-01-02 11:30'])
  t=pd.DataFrame(dict(timestamp=time,open=100.,close=[100.,102.,103.,101.,104.]))
  grid=m.grids(t);self.assertTrue(np.isfinite(grid.iloc[0].Q0));self.assertNotIn(pd.Timestamp('2014-01-01'),grid.index)
  self.assertTrue(np.isnan(m.grids(t.iloc[:-1]).iloc[0].Q0))
  self.assertTrue(np.isnan(m.grids(t.iloc[1:]).iloc[0].Q0))
  altered=t.copy();altered.loc[3,'timestamp']+=pd.Timedelta(minutes=1)
  self.assertTrue(np.isnan(m.grids(altered).iloc[0].Q0))
  benchmark=m.raw_audit.bars(t)
  np.testing.assert_allclose(grid.rv,benchmark.rv,rtol=1e-12,atol=1e-14)
  np.testing.assert_allclose(grid.O,benchmark['first'],rtol=1e-12,atol=1e-14)

 def test_grid_physical_prefix_and_future(self):
  time=pd.date_range('2014-01-01 10:00',periods=5,freq='10min').append(pd.date_range('2014-01-02 12:00',periods=5,freq='10min')).append(pd.date_range('2014-01-03 10:00',periods=5,freq='10min'))
  table=pd.DataFrame(dict(timestamp=time,open=100.,close=100*np.exp(.02*np.sin(np.arange(15)))))
  full=m.grids(table);cut=pd.Timestamp('2014-01-03')
  prefix=m.grids(table[table.timestamp.lt(cut)])
  pd.testing.assert_frame_equal(full.loc[full.index<cut],prefix)
  table.loc[table.timestamp.ge(cut),'close']*=1000.
  pd.testing.assert_frame_equal(full.loc[full.index<cut],m.grids(table).loc[lambda x:x.index<cut])

 def test_query_has_only_strictly_previous_personal_grid(self):
  raw=raw_sample();query=pd.DataFrame(dict(ticker=m.TICKERS,date=pd.Timestamp('2014-02-15')))
  for name in m.TICKERS:
   assert raw.loc[raw.ticker.eq(name),'date'].is_monotonic_increasing
  profiles={name:np.arange(len(raw.loc[raw.ticker.eq(name)]),dtype=float)[:,None]*np.ones((1,5)) for name in m.TICKERS}
  edges={name:np.repeat(profiles[name][:,:1],2,axis=1) for name in m.TICKERS}
  m.GRID[id(raw)]=profiles;m.EDGES[id(raw)]=edges
  a=m.add_grid(raw,query)
  trimmed=raw[raw.date.lt(query.date.iloc[0])].copy()
  m.GRID[id(trimmed)]={name:profiles[name][:len(trimmed.loc[trimmed.ticker.eq(name)])] for name in m.TICKERS}
  m.EDGES[id(trimmed)]={name:edges[name][:len(trimmed.loc[trimmed.ticker.eq(name)])] for name in m.TICKERS}
  pd.testing.assert_frame_equal(a,m.add_grid(trimmed,query))
  for name in m.TICKERS:
   dates=raw.loc[raw.ticker.eq(name),'date'].to_numpy();future=dates>=np.datetime64(query.date.iloc[0]);profiles[name][future]=1e20;edges[name][future]=1e20
  pd.testing.assert_frame_equal(a,m.add_grid(raw,query))
  first=query.copy();first.date=raw.date.min();self.assertTrue(m.add_grid(raw,first).Q0.isna().all())

 def test_alternative_units_equal_phases_and_threshold(self):
  p=training();R=m.prior.relative(p.rv.to_numpy(),p[['X0','X1','X2']].to_numpy());reg=m.prior.regression(p[['u549','v549']].to_numpy(),R)
  before=m.alternative(p,p.Q0.to_numpy());index=m.phases(p,reg)
  for factor in (1e-6,1e6):
   q=p.copy();q[['Q0','Q1','phase_o','phase_m']]*=factor
   np.testing.assert_allclose(m.alternative(q,q.Q0.to_numpy()),before,rtol=1e-12,atol=1e-14)
   changed=m.phases(q,reg)
   for j in (0,2,3,4,5):np.testing.assert_array_equal(changed[j],index[j])
  p.Q1=p.Q0
  _,_,grid,unstable,average,middle=m.phases(p,reg)
  self.assertFalse(unstable.any());np.testing.assert_array_equal(average,middle)
  self.assertIsNone(m.margin_threshold(np.array([0.,1.]),np.array([True,True]),np.array([False,False])))
  self.assertEqual(m.margin_threshold(np.array([0.,0.,1.]),np.array([True,True,True]),np.array([True,False,False])),0.)

 def test_eta_no_shared_outcomes_zero_targets_and_pre_isolation(self):
  p=training();cut=pd.Timestamp('2016-01-01');tau=cut-pd.Timedelta(days=126);eta=cut-pd.Timedelta(days=63)
  with patch.object(m.prior.earlier,'legacy_fit',lambda p,c:None):
   a=m.fit(p,cut);key=(1,m.TICKERS[0]);self.assertIsNotNone(a[4][key][4])
   pre=p.date.ge(tau)&p.tp.lt(eta)&p.tp.lt(cut)
   post=p.date.ge(eta)&p.tp.lt(cut)
   self.assertFalse(set(p.loc[pre,'tp'])&set(p.loc[post,'tp']))
   self.assertEqual(a[5][0,0],int(pre.sum()));self.assertEqual(a[6][0,0],int(post.sum()))
   changed=p.copy();changed.loc[post,'rv']*=100.
   b=m.fit(changed,cut);np.testing.assert_array_equal(a[3],b[3])
   self.assertEqual(a[4][key][4][0],b[4][key][4][0])
   for x,y in zip(a[4][key][4][1],b[4][key][4][1]):np.testing.assert_array_equal(x,y)
   changed=p.copy();changed.loc[changed.tp.ge(cut),'rv']=1e10
   b=m.fit(changed,cut);np.testing.assert_array_equal(a[3],b[3])
   for x,y in zip(a[4][key][1],b[4][key][1]):np.testing.assert_array_equal(x,y)
   zero=p.copy();zero.rv=0.;z=m.fit(zero,cut);np.testing.assert_array_equal(a[1],z[1]);np.testing.assert_array_equal(a[2],z[2])

 def test_no_grid_U_fallback_and_regret_identity(self):
  p=training();cut=pd.Timestamp('2016-01-01')
  with patch.object(m.prior.earlier,'legacy_fit',lambda p,c:None),patch.object(m.prior.earlier,'controls',lambda q,l:(np.ones(len(q)),np.full(len(q),2.))):
   model=m.fit(p,cut);q=p.iloc[-20:].copy();result=m.decide(q,model);detail=m.phase_table(q,result)
   V,D,J,U,other,*_=result
   own=np.mean(m.loss(q.rv.to_numpy(),V[:,0]));baseline=np.mean(m.loss(q.rv.to_numpy(),U))
   self.assertAlmostEqual(own-baseline,-detail['regret'],places=12)
   no=q.copy();no.Q0=np.nan;out=m.decide(no,model)
   np.testing.assert_array_equal(out[0],np.repeat(out[3][:,None],3,axis=1));np.testing.assert_array_equal(out[4],out[0])
   self.assertFalse(out[6].any())
   q.rv=1e20;np.testing.assert_array_equal(m.decide(q,model)[0],V)
   self.assertEqual(m.decide(p.iloc[:0],model)[0].shape,(0,3))


if __name__=='__main__':unittest.main(verbosity=2)
