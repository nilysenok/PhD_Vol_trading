from core703 import *
import unittest
def toy(end,plain=False):
 rng=np.random.default_rng(42)
 ds=np.arange('2014-01-01',f'{end+1}-01-01',dtype='datetime64[D]')[::3]
 ds=np.unique(np.append(ds,BAD))
 out=[]
 for i in range(17):
  d=ds if i!=5 or plain else np.delete(ds,155)
  y=np.ones(len(d)) if plain else np.exp(rng.standard_normal(len(d)))
  if not plain:
   y[::37]=0
   if i==3:y[d==BAD]=np.nan
  out.append((d,y))
 return out
def see(ax,d):
 return observe(ax,d,np.ones((len(d),17,3)))
class Test(unittest.TestCase):
 def test_bands(self):
  assert peer([2.,4.,8.])==(False,True,(False,True,False,False,False))
  assert peer([0.,2.,9.])==(False,True,(True,False,False,False,True))
  assert peer([3.,4.])[0] and not peer([4.,4.])[1]
  assert peer([6.])[2][2]
 def test_limits(self):
  a=toy(2016,True);d=a[0][0]
  st=see(a,d[65:67])[2]
  assert not st[0].any() and st[1,:,:,0].all() and not st[...,1:].any()
  a[1][1][65]=2
  a[1][1][64]=4
  b=see(a,d[66:67])[2]
  assert not b[0,1,:,4:].any()
  a[1][1][:]=0
  assert not see(a,d[66:67])[2].any()
 def test_alignment(self):
  a=toy(2016);d=a[0][0];r=see(a,d[156:157])[2]
  assert not r[0,0].any()
  s=see(a,d[157:200])
  for j in range(43):
   day=d[j+157]
   cut=[(x[x<day],y[x<day]) for x,y in a]
   change=[(x,np.where(x<day,y,999.)) for x,y in a]
   for z in (cut,change):
    for old,new in zip(s,see(z,[day])):np.testing.assert_equal(old[j],new[0])
  r=see(a,d[d.searchsorted(BAD):d.searchsorted(BAD)+2])[2];assert not r[1,3].any()
 def test_whole(self):
  for end in (2016,2018):
   ax=toy(end)
   for year in range(2015,end+1):
    meta=dict(branch='synthetic',year=year)
    a=[(d[d<np.datetime64(f'{year+1}-01-01')],y[d<np.datetime64(f'{year+1}-01-01')]) for d,y in ax]
    days=a[0][0];days=days[days>=np.datetime64(f'{year}-01-01')]
    snap=see(a,days);cover=seal(meta,a,days,snap);res=link(meta,a,days,snap)
    assert len(cover)==51 and len(res['counts'])==1224 and len(res['contrasts'])==54
    for m,h in enumerate(H):
     assert sum(x['usable'] for x in cover if x['h']==h)==res['annual'][m]['usable']
     for row in res['contrasts']:
      if row['h']!=h:continue
      vals=[];feat=[]
      for i,(d,y) in enumerate(a):
       for z in range(2):
        hit=[];flag=[]
        for t in np.flatnonzero((snap[2][:,i,m,0]==1)&(snap[2][:,i,m,1]==z)):
         k=snap[0][t,i];j=k+h
         if j>=len(y) or d[k]!=days[t] or not np.isfinite(y[j]):continue
         r=y[j]/snap[1][t,i,m];c=row['target']
         if c=='c' and r>4 or c=='m' and r<=4:continue
         hit.append({'c':r,'m':r-4,'p':float(r>4)}[c]);flag.append(snap[2][t,i,m,2+FLAGS.index(row['flag'])])
        if hit:vals.extend(hit-np.mean(hit));feat.extend(flag-np.mean(flag))
      if row['weight']:
       b=np.linalg.lstsq(np.array(feat)[:,None],vals,rcond=None)[0][0]
       assert abs(b-row['delta'])<1e-10
if __name__=='__main__':unittest.main()
