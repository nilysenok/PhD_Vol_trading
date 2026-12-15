from score635 import *
e=load(D/'events635.csv');m=load(D/'params635.csv');cal=load(D/'calibration635.csv')
k=['branch','block','h'];j=k+['channel']
assert len(e)==612 and len(m)==11934 and len(cal)==18
for z,c in cal.set_index(j).iterrows():
 sub=e.set_index(j).sort_index().loc[z]
 assert len(sub)==34 and sub.n.sum()==c.n and sub.events.sum()==c.events
 assert sub[sub.z==1].events.sum()==c.hits and sub[sub.z==1].n.sum()==c.alert
 a=m.set_index(k).sort_index().loc[z[:3]].reset_index(drop=True)
 for q in (0,1):
  dat=a[a.model=='E'] if q==0 else a[(a.model=='R')&(a.channel==z[3])]
  x=sub.reset_index(drop=True).merge(dat,on=['ticker','z'] if q else ['ticker'])
  assert len(x)==34
  for l in 'gu':
   p=x['p'+l]
   brier=fsum(x.events*(1-p)**2+(x.n-x.events)*p**2)/x.n.sum()
   severity=fsum(abs(x.s1-x.events*x[l+'1']))/x.events.sum()
   np.testing.assert_allclose([brier,severity],[c['b'+str(q)+l],c['e'+str(q)+l]],atol=1.e-13,rtol=0.)
 totals=cal[(cal.block==z[1])&(cal.h==z[2])]
 assert totals.events.nunique()==1 and totals.n.nunique()==1
a=m[m.model=='E'].groupby(k)
for tag in ['ng','mg']:
 for rule in 'RL':
  states=m[m.model==rule].groupby(j+['z'])[tag].first().groupby(j).sum()
  for s in 'PIB':np.testing.assert_allclose(states.xs(s,level='channel'),a[tag].first(),rtol=1.e-13)
assert (e.events<=e.n).all() and (e.loc[e.events==0,'s1']==0).all()
print('empty',(e.n==0).sum(),'no event',(e.events==0).sum())
print('PASS')
