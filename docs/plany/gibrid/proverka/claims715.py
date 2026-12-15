from pre715c import *
print(hashlib.sha256((P/'deep_715/ANALIZ.md').read_bytes()).hexdigest())
s=load(D/'support715.csv');g=load(D/'gate715.csv')
assert g.passed.sum()==15 and g.outer.min()==1 and g.names.min()==17
for b,n in [('full',4),('T2019',12)]:
 f=g[g.branch==b];assert (f.n==n).all() and (f.wins==n-1-(f.h==22).astype(int)).all()
 for ch in CH:
  x=s[(s.branch==b)&(s.channel==ch)]
  for h,pool,count,m in [(1,48,384,17),(5,44,316,17),(22,27,27,1)]:
   t=x[x.h==h]
   cold=t[t.block=='2015Q1']
   assert cold.usable.sum()==411 and cold.missing.sum()==592
   u=t[t.block=='2015Q2']
   assert (u.origins==pool).all() and (u.pooled==pool).all()
   assert (u.usable==61).all() and u.pairs.sum()==count and u.active.sum()==m
   if h==22:
    a=u[u.pairs>0]
    assert len(a)==1 and a.iloc[0].ticker=='IRAO'
    assert a.iloc[0].pos==(6 if ch=='A' else 5) and a.iloc[0].neg==5
  ex=x[(x.h==22)&~x.block.str.contains('Q')]
  assert ex.pairs.sum()==(3274 if b=='full' else 11842) and (ex.pooled==(218 if b=='full' else 722)).all()
  if ch=='S':
   t=(ex.pos.sum(),ex.up.iloc[0],ex.neg.sum(),ex.down.iloc[0])
   print(b,t);assert t==((559,47,535,45) if b=='full' else (1866,149,1834,144))
print('PASS')
