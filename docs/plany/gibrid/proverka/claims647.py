from score647 import *
print(hashlib.sha256((P/'deep_647/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'647.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['DR','QR','FR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['DR','QR','FR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
d=get('decision');j=d[d.outer]
assert not d.passed.any() and len(j)==1 and set(zip(j.branch,j.h,j.signal,j.wins,j.names))=={('T2019',22,'F',0,10)}
assert get('support').active.sum()==126
t=loss.xs(22,level='h')*1e6
p=external('params')
z=c.set_index(['block','h','signal'])
n16=names('2016',22);n18=names('2018',22)
check(delta,[[-59.94,-391.97,14.85],[138.23,-4551.15,-976.79],[3996.48,1067.40,-2247.81],[304.69,556.59,-2530.94],[-728.33,9083.89,-954.02],[-49.87,572.24,6435.61]])
cmp=[[r[chan+ctrl]-r[chan+'R'] for ctrl in 'EGCLU'] for _,r in t.iterrows() for chan in 'DQF']
print('LU pairs',np.array(cmp)[:,3:])
check(np.array(cmp)[:,:3],[[1416.81,2182.19,-483.06],[1819.80,-746.88,-16.68],[1387.1,-4062.09,-391.88],[584.53,-647.41,100.45],[611.15,-25.29,1286.36],[712.36,5838.08,917.76]])
assert (np.array(cmp)[:,3:]>0).all()
check(c[(c.signal=='DR')&(c.h==22)][['level','sorting','cost']]*1e6,[[5254.04,3679.59,4937.15],[-506.42,1260.42,803.86]])
assert (n16.loc['t'].DR>0).all() and (n16.loc['month'].DR>0).sum()==6 and (n16.loc['ticker'].DR>0).sum()==13
assert (n18.loc['month'].DR>0).sum()==3
q=p[(p.h==22)&(p.rule=='DR')]
check(q.groupby('block')[['capped0','capped1']].sum(),[[17,0],[0,0]])
check(q.groupby('block').theta0.first(),[-.088,-.007],3)
check([n16.loc['t'].QR['1'],n18.loc['t'].QR['0']],[-5.67,-559.24])
assert n16.loc['ticker'].QR.LSRG<0 and n18.loc['ticker'].QR.LSRG<0
u=names('2016',5);v=names('2018',5)
assert (u.loc['ticker'].QR>0).sum()==1 and (u.loc['month'].QR>0).sum()==3 and (v.loc['ticker'].QR>0).sum()==16
check(v.loc['month'].QR['2018-04'],9775.38)
check(z.loc[('2018',5,'QR'),['between_date','within_date']]*1e6,[8933.45,54.15])
assert (n18.loc['t'].FR>0).all() and (n18.loc['month'].FR>0).sum()==3 and (n18.loc['ticker'].FR>0).sum()==10
check(n18.loc['month'].FR['2018-03'],10584.09)
check(z.loc[('2018',22,'FR'),['between_date','within_date']]*1e6,[8431.83,-163.81])
check(z.loc[('2016',22,'FR'),['sorting','level','cost']]*1e6,[4601.98,-3634.66,3215.13])
check(g[g.signal=='FR'][['up','false_up']].iloc[1],[2464,1751])
check(g[g.signal=='FR'][['best_v','cost','linear','logpart']].iloc[1]*1e6,[7798.41,-17465.54,39832.51,-33396.89])
assert not d[(d.h==22)&(d.signal=='F')].wins.any()
check(a[a.rule.isin(['XP','DR','QR','FR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.821977,2.958813],[4.828879,3.031349],[4.869883,3.101936],[7.951576,2.669094],[7.949831,2.658049],[7.952041,2.679168],[7.95257,2.73762]],6)
print('PASS')
