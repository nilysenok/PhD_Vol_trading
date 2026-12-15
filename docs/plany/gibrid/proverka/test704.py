from core704 import *
from test703 import toy,see,Test,unittest
import pandas as pd
class Extra(unittest.TestCase):
 def test_limit(self):
  z=contributions(np.array([0.,4.,5.]),np.ones(3),np.ones(3))
  np.testing.assert_equal(z,[[1.,0,0,0,0],[1.,0,4,0,4],[0.,1.,0,1.,5.]])
  assert np.isnan(rates(z[:2].sum(0))[2]) and np.isnan(rates(z[2])[0])
  assert np.isnan(rates(z[0]*0)).all()
 def test_toy(self):
  y=np.arange(128,dtype=float)%10
  f=np.array([[(k>>j)&1 for j in range(7)] for k in range(128)])
  a=Sample(np.arange(128),f,contributions(y,np.ones(128),np.ones(128)))
  p=Sample(a.v,f,contributions(y[::-1],np.ones(128),np.ones(128)))
  t={(i,h):p for i in range(17) for h in H}
  t[0,1]=a
  peer=others(t,0,1)
  np.testing.assert_equal(peer.z,np.tile(p.z,(16,1)))
  assert not check_support(a,Sample(*[v[:0] for v in p]))
  mdl=groups(a,peer)
  for state in f:
   rates0=evalrow(mdl,state);prices=prediction(rates0,1,1)
   assert len(prices)==18
   sel=f[:,0]==state[0]
   assert abs(prices['000']-(y[sel].sum()+22*y.mean())/(64+22))<1e-11
   allsel=(f[:,:4]==state[:4]).all(1)
   assert abs(prices['ALL']-(y[allsel].sum()+22*y.mean()/8)/(8+22/8))<1e-11
   assert abs(prices['000']-prices['XI'])<1e-11
   for ch,j in zip(FLAGS,range(1,7)):
    wh=sel&(f[:,j]==state[j])
    assert abs(rates0[ch][3]-(y[wh].sum()+11*y.mean())/(32+11))<1e-11
 def test_synthetic_branches(self):
  rows=[];crossed=0
  for branch,end in [('full',2016),('T2019',2018)]:
   d0=np.arange('2014-01-01',f'{end+1}-01-01',dtype='datetime64[D]')
   ax=[];rng=np.random.default_rng(42)
   for i in range(17):
    d=np.delete(d0,480) if i==0 else d0
    y=np.exp(rng.standard_normal(len(d)));y[::37]=0.
    if NAMES[i]=='IRAO':y[d==BAD]=np.nan
    ax.append((d,y))
   days=ax[1][0];days=days[days>=np.datetime64('2015-01-01')]
   xp=np.ones((len(days),17,3))
   snap=observe(ax,days,xp)
   for p in [*pd.period_range('2015Q1',f'{end-1}Q4',freq='Q'),pd.Period(end,freq='Y')]:
    cut=np.datetime64(p.start_time,'D')
    stop=np.datetime64(p.end_time,'D')
    t=training(days,ax,cut,snap,xp)
    phys=[(x[x<cut],y[x<cut]) for x,y in ax]
    d=days[days<cut]
    shot=training(d,phys,cut,observe(phys,d,xp[:len(d)]),xp[:len(d)])
    masked=[(x,np.where(x<cut,y,10.)) for x,y in ax]
    moved=training(days,masked,cut,see(masked,days),xp)
    for k,item in t.items():
     for j in range(3):
      np.testing.assert_equal(item[j],shot[k][j]);np.testing.assert_equal(item[j],moved[k][j])
     i,h=k
     starts=ax[i][0][ax[i][0].searchsorted(item.v)-h]
     crossed+=np.count_nonzero(starts.astype('datetime64[M]').astype(int)//3!=item.v.astype('datetime64[M]').astype(int)//3)
    current=(days>=cut)&(days<=stop)
    rows.extend(support(t,dict(branch=branch,block=str(p)),snap[2][current]))
  assert crossed>0 and len(rows)==918
  print(gate(rows));assert all(r["passed"] for r in gate(rows))
  next(r for r in rows if r['block']=='2015Q2' and r['branch']=='full' and r['h']==1)['active']=0
  assert gate(rows)[0]['passed']==0 and sum(x['passed'] for x in gate(rows))==5
if __name__=='__main__':unittest.main()
