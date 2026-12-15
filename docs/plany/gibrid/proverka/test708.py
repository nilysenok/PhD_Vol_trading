from core708 import *
from itertools import combinations
import unittest,pandas as pd
def eq(a,b):np.testing.assert_allclose(a,b,atol=1.e-12,rtol=1.e-12)
def oracle(x):
 def rel(u,v):return (u-v)/(u+v) if u+v else 0
 def yy(row):return {j:a for j,a in enumerate(row) if np.isfinite(a)}
 current=yy(x[-1]);orig=list(current);turn={k:current[orig[i-1]] for i,k in enumerate(orig)}
 past=[yy(r) for r in x[:-1]]
 def overlap(a,b):return [rel(v[a],v[b]) for v in past if a in v and b in v]
 pair=list(combinations(orig,2))
 recorded=sorted(set().union(*past))
 edges={}
 for a,b in combinations(recorded,2):
  w=overlap(a,b)
  if len(w)>1:edges[a,b]=fsum(w)/len(w);edges[b,a]=-edges[a,b]
 used=set();paths=0;good=0;out=[]
 for a,b in pair:
  if (a,b) not in edges:continue
  good+=1
  links=[(edges[a,c]+edges[c,b])/2 for c in recorded if (a,c) in edges and (c,b) in edges]
  if not links:continue
  used.update([a,b]);paths+=len(links)
  scores=[edges[a,b],sum(int(a in v)-int(b in v) for v in past)/22,fsum(links)/len(links)]
  out.append([rel(v[a],v[b])*g for v in (current,turn) for g in scores]+[abs(rel(current[a],current[b])),len(orig)/51])
 return [1,len(orig),len(pair),sum(bool(overlap(a,b)) for a,b in pair),good,len(out),len(orig)-len(used),paths,int(bool(out))],np.mean(out,axis=0) if out else np.zeros(8)
class Tests(unittest.TestCase):
 def test_limit(self):
  empty=np.zeros((23,51));assert not one(empty[:-1])[0].any()
  C,S=one(empty);eq(C,[1,51,1275,1275,1275,1275,0,1275*49,1]);eq(S,[0]*7+[1.])
  empty[:21,:]=np.nan
  C,S=one(empty);eq(C,[1,51,1275,1275,0,0,51,0,0]);eq(S,0)
 def test_path(self):
  x=np.full((23,51),np.nan)
  x[:4,1]=1;x[:2,4]=2;x[2:4,9]=3;x[4:6,[4,9]]=[6,1];x[6,1]=0
  x[-1,[1,4,9,10]]=[2,5,0,1]
  c,s=one(x);eq(c,[1,4,6,3,3,3,1,3,1])
  assert s[1]!=0 and s[2]!=s[0]
  e,v=oracle(x);eq(c,e);eq(s,v)
 def test_visibility(self):
  rng=np.random.default_rng(42)
  for n in (6,15,51):
   x=rng.random((23,51));x[:,n:]=np.nan;x[rng.random(x.shape)<.27]=np.nan
   c,s=one(x);e,v=oracle(x);eq(c,e);eq(s,v)
   d,t=one(x*rng.uniform(.25,25.,(23,1)));eq(c,d);eq(s,t)
 def test_calendar(self):
  for year in (2016,2018):
   first=np.datetime64('2014-01-01')
   dates=np.arange(first,np.datetime64(f'{year+1}-01-01'),4)
   dates=np.unique(np.append(dates,BAD));days=dates[dates>=np.datetime64('2015-01-01')]
   d=np.delete(dates,len(dates)//2)
   rng=np.random.default_rng(year)
   E=rng.uniform(size=(len(d),51));E[d==BAD]=np.nan
   cuts=[*pd.period_range('2015Q1',f'{year-1}Q4',freq='Q'),pd.Period(year,freq='Y')]
   positions=[]
   for b in cuts:
    cut=np.datetime64(b.start_time,'D')
    stop=np.datetime64(b.end_time,'D')+1
    positions.extend(np.flatnonzero((days>=cut)&(days<stop))[[0,-1]])
    v=labels(days,[d]*17,cut)
    assert (v[~np.isnat(v)]<cut).all() and BAD not in v[:,3]
   c,z=query(d,E,days,positions)
   for j in positions:
    clone=E.copy();clone[d>=days[j]]=clone[d>=days[j]][::-1]
    a,s=one(clone[d<days[j]]);eq(a,c[j]);eq(s,z[j])
   duplicate=np.diff(d.searchsorted(days))==0
   assert duplicate.any();eq(z[1:][duplicate],z[:-1][duplicate])
 def test_gate(self):
  assert all(r[-1]==0 for r in contrasts([np.ones((10,8))]*17))
  x=np.random.default_rng(41).normal(size=(41,8));x[:,2]=-x[:,0]
  rows=list(contrasts([x]*17));assert len(rows)==12 and sum(v[-1] for v in rows)==11
if __name__=='__main__':unittest.main()
