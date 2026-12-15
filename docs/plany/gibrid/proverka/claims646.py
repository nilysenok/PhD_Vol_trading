from score646 import *
print(hashlib.sha256((P/'deep_646/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'646.csv'))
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
d=get('decision');j=d[d.outer]
assert not d.passed.any() and len(j)==1 and set(zip(j.branch,j.h,j.signal,j.wins,j.names))=={('full',22,'S',0,14)}
assert get('support').active.sum()==126
t=loss.xs(22,level='h')*1e6
x=get('xterms');x=x[x.h==22].set_index(['block','rule'])[['level','sorting','cost','gain']]*1e6
for y in ['2016','2018']:
 for channel in 'SVA':
  r=x.loc[(y,channel+'R')]-x.loc[(y,channel+'G')]
  print(y,channel,r.tolist())
p=external('params')
for rule,h,target in [('SR',22,[.03583673,.04216821]),('VR',5,[.03414106,-.01630102])]:
 u=p[(p.rule==rule)&(p.h==h)]
 assert not u.capped.any() and (u.groupby('block').theta.nunique()==1).all()
 check(u.groupby('block').theta.first(),target,8)
z=c.set_index(['block','h','signal'])
n16=names('2016',22);n18=names('2018',22)
check(delta,[[-4.93,9.73,-.79],[79.56,-4000.92,-50.41],[1814.28,-4871.27,-4284.73],[290.16,-317.12,-73.58],[24.39,3469.1,-317.41],[597.54,2306.59,-3438.23]])
check(t[['SU','SL','SE','SG','SC']].sub(t.SR,axis=0),[[1077.05,889.12,881.41,2156.52,1793.17],[37.79,5391.06,2652.43,1846.87,841.11]])
assert (n16.loc['t'].SR>0).all()
for frame,nn,mm in [(n16,14,7),(n18,10,3)]:
 assert (frame.loc['ticker'].SR>0).sum()==nn and (frame.loc['month'].SR>0).sum()==mm and frame.loc['ticker'].SR.AFLT<0
 assert (frame.loc['ticker'].AR>0).sum()==2 and (frame.loc['t'].AR<0).all()
check([n18.loc['month'].SR['2018-03'],n18.loc['t'].SR['0']],[882.67,-78.02])
check(c[(c.signal=='SR')&(c.h==22)][['level','between_date','within_date','cost']]*1e6,[[-14.71,2524.25,-69.49,625.77],[-172.48,1411.48,138.34,779.81]])
check(g[g.signal=='SR'][['linear','logpart']]*1e6,[[2540.97,-726.68],[-1363.32,1960.85]])
check(g[g.signal=='SR'][['false_up','up']],[[1407,1937],[1386,1922]])
check(d[(d.signal=='S')&(d.h==22)].wins,[2,0])
assert (names('2016',5).loc['ticker'].VR<0).all() and (names('2018',5).loc['ticker'].VR>0).all()
check(c[(c.signal=='VR')&(c.h==5)][['between_date','within_date']]*1e6,[[-3404.76,-39.33],[3488.29,190.05]])
check((loss.VR-loss.VC).loc['2018',5]*1e6,2994.16)
check(n18.loc['month'].VR['2018-03'],2586.07)
assert (n16.loc['month'].VR>0).sum()==1
check(t.AR-t.AC,[4136.49,3022.48])
check(x.loc[('2016','AR'),['level','sorting','cost']],[1449.21,-802.24,4931.70])
check(x.loc[('2018','AR'),['cost','sorting']],[856.25,-2497.72])
check(p[(p.h==22)&(p.rule=='AR')].groupby('block')[['ready','capped']].sum(),[[4284,2],[4318,0]])
check(a[a.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.825071,3.023997],[4.880039,3.066680],[4.889273,3.052675],[7.951576,2.669094],[7.950031,2.666242],[7.948675,2.67418],[7.957159,2.675213]],6)
s=get('support')
assert s[s.active].filter(like='cosine').max().max()<.803
print('PASS')
