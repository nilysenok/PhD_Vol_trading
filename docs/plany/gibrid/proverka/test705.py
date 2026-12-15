from core705 import *
from test704 import Extra,Test,unittest,pd
class Checks(unittest.TestCase):
 def test_shape(self):
  y=np.array([0.,1.,4.,8.,12.,1.e7])
  z=atoms(y,np.ones_like(y),np.ones_like(y))
  eq(z[2],[1,2,1,4]);eq(z[4,2]/12,9/16)
  assert z[:,0].argmax()==2 and np.all(np.diff(z[:,1])>0) and z[-1,1]<8
  assert (z[0]==0).all()
 def test_decision(self):
  for ch,r in FAM.items():
   for n in (4,12):
    a={code:np.ones(n+1) for code in RULES}
    a[r]*=0
    assert verdict(ch,a,9)['passed'] and not verdict(ch,a,8)['passed']
    for ctrl in AGAINST[ch]:
     a[ctrl][-1]=1.e-10
     assert not verdict(ch,a,17)['passed']
     a[ctrl][-1]=1.
    a['XP'][:n//4+1]=0
    assert not verdict(ch,a,17)['passed']
 def test_one_class(self):
  f=np.ones((23,8),np.uint8)
  for y in (1.,12.):
   z=atoms(np.full(23,y),np.ones(23),np.ones(23))
   a=Sample(np.arange(23),f,z)
   bank=estimate(a,a)
   eq(bank['J',7][2],bank['J',1][2])
   assert bank['J',7][0]==0
   assert not adequate(a,Sample(a.v,f,z*0))[2]
 def test_paths(self):
  rows=[]
  for branch,end in [('full',2016),('T2019',2018)]:
   d0=np.arange('2014-01-01',f'{end+1}-01-01',dtype='datetime64[D]')
   ax=[];rng=np.random.default_rng(42)
   for i in range(17):
    d=np.delete(d0,480) if not i else d0
    y=np.exp(rng.standard_normal(len(d)));y[::37]=0.
    if NAMES[i]=='IRAO':y[d==BAD]=np.nan
    ax.append((d,y))
   days=d0[d0>=np.datetime64('2015-01-01')]
   xp=rng.uniform(.25,2.,(len(days),17,3))
   snap=observe(ax,days,xp)
   for p in [*pd.period_range('2015Q1',f'{end-1}Q4',freq='Q'),pd.Period(end,freq='Y')]:
    cut=np.datetime64(p.start_time,'D')
    stop=np.datetime64(p.end_time,'D')
    t=sample(days,ax,cut,snap,xp);past=training(days,ax,cut,snap,xp)
    for k,obj in t.items():
     np.testing.assert_equal(obj.v,past[k].v);eq(obj.z[:,3],past[k].z[:,4])
    here=(days>=cut)&(days<=stop)
    cv,cells,ms,f=block(dict(branch=branch,block=str(p)),t,snap[2][here],xp[here])
    rows.extend(cv)
    for j in np.flatnonzero(here)[[0,-1]]:
     for z in [[(d[d<days[j]],y[d<days[j]]) for d,y in ax],[(d,np.where(d>=days[j],999.,y)) for d,y in ax]]:
      for ref,x in zip(snap,observe(z,[days[j]],xp[j:j+1])):np.testing.assert_equal(ref[j],x[0])
    for (h,i),val in f.items():
     assert val.shape==(here.sum(),22)
     if p==pd.Period('2015Q1'):np.testing.assert_equal(val,np.tile(xp[here,i,H.index(h),None],(1,22)))
     else:
      ff=snap[2][here,i,H.index(h)]
      for j in np.flatnonzero(ff[:,0])[:1]:
       state=dict(zip(COLS,code(ff[j:j+1,1:])[0]));state['0']=0
       for k,rule in enumerate(R):
        vals=[next(x['m'+str(l)] for x in cells if x['h']==h and x['ticker']==NAMES[i] and x['flag']==ch and x['state']==state[ch]) for l,ch in enumerate(rule)]
        eq(fsum(vals)*xp[here,i,H.index(h)][j],val[j,k])
  assert all(r['passed'] for r in gate(rows))
if __name__=='__main__':unittest.main()
