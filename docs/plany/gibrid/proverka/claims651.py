from score651 import *
print(hashlib.sha256((P/'deep_651/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'651.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['SR','VR','AR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['SR','VR','AR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
d=get('decision')
assert not d[['outer','passed','wins']].values.any()
sup=get('support')
assert sup.active.sum()==126 and set(sup.groupby(['branch','h','signal']).active.sum())=={3,11}
check(delta,[[-.03,-.42,.09],[-.20,-.66,-.05],[.17,.27,-.02],[.13,.75,1.27],[-.93,-5.26,-.36],[-.97,-1.12,-.45]])
for own in [False,True]:
 def outer(file):
  m=external(file) if own else load(P/'early_651'/(file+'.csv'))
  return m[m.block.isin(['2016','2018'])]
 x=outer('balance')
 t=outer('decomposition')
 u=t[t.h==22]
 lim=np.array([5.6e-16,1.2e-19,4.1e-20,2.e-19,2.e-18])
 out=np.array([abs(x.errorR).max(),abs(x.meanR).max(),abs(x.rmsR-x.rmsU).max(),abs(u.level).max(),abs(u.between_date).max()])
 print(own,out,lim,out<=lim)
 if not own:assert (out<=lim).all()
for m in 'SVA':
 for o in 'EGU':assert abs(loss[m+'R']-loss[m+o]).max()<4.e-10
 assert loss.loc[('2018',22),m+'L']<loss.loc[('2018',22),m+'R']
for year in ['2016','2018']:
 r=loss.loc[(year,1)]
 print('A vs controls',year,r.AR-r[['A'+t for t in 'LEGUC']])
 assert r.AR>r[['A'+t for t in 'LEGUC']].min()
p=external('params')
check(p[(p.h==22)&(p.rule=='VR')].groupby('block').theta.first(),[-.00133,-.00396],5)
check(x[(x.h==22)&(x.channel=='V')].groupby('block').rmsR.mean(),[.000012,.000031],6)
for file,sign in [(D/'decomposition650.csv',1),(D/'decomposition651.csv',-1)]:
 t=load(file);u=t[(t.h==22)&(t.block=='2018')&t.signal.isin(['SR','VR'])]
 assert len(u)==2 and (sign*u.within_date>0).all()
s=names('2016',22);t=names('2018',22)
for x,i,j,sg in [(s,9,9,1),(t,8,5,-1)]:
 assert (x.loc['ticker'].VR>0).sum()==i and (x.loc['month'].VR>0).sum()==j and (sg*x.loc['t'].VR>0).all()
check([s.loc[('ticker','MTLR'),'VR'],*t.loc[('ticker','MTLR'),['VR','AR']]],[.14,-.69,-1.04])
r=g[g.signal=='VR']
check(r[['up','false_up']],[[2002,1482],[1983,1432]],0)
check(r.iloc[0].best_v*1e6,.06)
check(a[a.rule.isin(['XP','VR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.833425,3.026213],[7.951576,2.669094],[7.951576,2.669095]],6)
print('PASS')
