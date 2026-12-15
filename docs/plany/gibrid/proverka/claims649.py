from score649 import *
print(hashlib.sha256((P/'deep_649/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'649.csv'))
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
assert not d.passed.any() and len(j)==1 and set(zip(j.branch,j.h,j.signal,j.wins,j.names))=={('T2019',1,'A',0,11)}
assert get('support').active.sum()==126
t=loss.xs(22,level='h')*1e6
z=c.set_index(['block','h','signal'])
n16=names('2016',22);n18=names('2018',22)
cmp=[[r[chan+ctrl]-r[chan+'R'] for ctrl in 'LEGUC'] for _,r in t.iterrows() for chan in 'SVA']
print('vs L E G U C',cmp)
check(delta,[[.51,-82.18,17.52],[12.91,-11.65,-668.64],[-256.05,-15.74,-17.46],[-7.93,155.70,127.25],[-75.31,9.22,-66.55],[8.43,41.45,-226.17]])
check(np.array(cmp)[:,[1,2,3,0,4]],[[-241.85,-200.88,-113.36,-160.52,-439.89],[-18.40,631.93,56.62,18.46,106.03],[-76.43,-47.19,38.29,-47.32,251.61],[24.42,33.69,19.97,30.45,459.98],[64.97,-92.83,25.91,122.29,50.17],[-139.18,-196.03,-189.61,-170.92,-224.51]])
check(g[g.signal=='SR'].best_v.iloc[1]*1e6,26.)
check(c[(c.signal=='SR')&(c.h==22)][['within_date','between_date']]*1e6,[[-160.53,-3.99],[24.78,-1.38]])
for n,k1,k2 in [(n16,2,3),(n18,7,8)]:
 assert (n.loc['month'].SR>0).sum()==k1 and (n.loc['ticker'].SR>0).sum()==k2 and n.loc['t'].SR['1']<0
check(c[(c.signal=='VR')&(c.h==22)][['level','sorting','cost']]*1e6,[[-35.32,79.02,59.44],[.77,42.03,1.36]])
assert (n18.loc['t'].VR>0).all() and (n18.loc['month'].VR>0).sum()==5
check([n18.loc['month'].VR['2018-03'],n16.loc['ticker'].VR.MTLR,n18.loc['ticker'].VR.MTLR],[43.78,-57.23,60.04])
check(c[(c.signal=='AR')&(c.h==1)].within_date*1e6,[26.94,120.42])
assert not d[(d.h==1)&(d.signal=='A')].wins.any()
assert (n18.loc['ticker'].AR>0).sum()==11
check([n18.loc['ticker'].AR.SBER,n18.loc['month'].AR['2018-03']],[-227.62,-301.76])
check(g[g.signal=='AR'][['up','false_up']].iloc[1],[1986,1404])
check(z.loc[('2018',22,'AR'),['within_date','cost']]*1e6,[-185.90,39.79])
check(a[a.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.835988,3.027491],[4.833933,3.026059],[4.833594,3.026194],[7.951576,2.669094],[7.951668,2.669416],[7.951507,2.669136],[7.951749,2.669390]],6)
check(g[g.signal=='VR'][['linear','logpart']].iloc[1]*1e6,[55.05,-13.6])
p=external('params')
print(p[p.h==22].groupby(['block','rule']).capped.sum())
assert not p[(p.h==22)&p.rule.str.endswith('R')].capped.any()
assert p[(p.h==22)&(p.capped>0)][['block','rule','ticker','capped']].values.tolist()==[['2016','VG','LSRG',1],['2016','VG','PHOR',1]]
print('PASS')
