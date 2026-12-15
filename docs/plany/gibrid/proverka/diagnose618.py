from score618 import *
history=load(D/'history618.csv').set_index(['branch','block','h','ticker'])
weights=load(D/'weights618.csv')
z=load(D/'freeze618.csv')
q=load(D/'features618.csv')
prior=load(D/'freeze616.csv')
key=['branch','block','h','rule']
assert z[z.rule.isin(['B','XP','T'])].set_index(key).sort_index().equals(prior[prior.rule.isin(['B','XP','T'])].set_index(key).sort_index())
print('162 B XP T SHA PASS')
for label in 'ORH':
 a=z.pivot(index=key[:3],columns='rule',values='sha256')
 print(label,{r:sum(a[label+'R']==a[r]) for r in RULES[:5]+[label+'K',label+'C']})
for br,y in (('full',2016),('T2019',2018)):
 raw=read(y)
 raw=raw[raw.date.dt.year>=2015]
 ax=axis(raw)
 for b in blocks(y)[1:]:
  ds=raw.loc[raw.date.between(b.start_time,b.end_time),'date'].to_numpy(dtype='datetime64[D]')
  for h in H:
   for name,(d,obs) in zip(NAMES,ax):
    row=history.loc[(br,str(b),h,name)]
    for j,s in enumerate((min(ds),max(ds))):
     ids=np.flatnonzero((d<s)&np.isfinite(obs)&(np.arange(len(d))>=h))
     assert row['n'+str(j)]==len(ids)
     assert row['v'+str(j)]==(str(d[ids[-1]]) if len(ids) else 'NaT')
print('918 endpoints n and v by direct calendar count PASS')
assert (weights.loc[weights.rule.str.endswith('K'),'change']==0.).all()
print('frozen constancy PASS')
alpha=np.cosh(.1)-1
print('scenario',alpha,.5*alpha/3)
assert round(alpha,4)==.005 and round(.5*alpha/3,5)==.00083
# Equal common relative innovation, heterogeneous expert spreads
S=Filter(1)
b=np.array([.1]*9+[-.1]*8)
for i in range(17):
 S.A[i]+=linear(2.,b[i],np.ones(4),np.full(4,.5))
S.n+=1
a=margins(S.A,S.n)
print('G,H simultaneous equal shock example',a[:,[0,3]])
assert (a[:,0]!=a[:,3]).any()
