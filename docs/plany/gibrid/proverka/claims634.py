from score634 import *
print(hashlib.sha256((P/'deep_634/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'634.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
cov=external('summary')
check(cov[['active','M','I','B']],3*[[4284,429,134,2656]]+3*[[4318,437,149,2528]])
p=external('params')
for a in get('params').err,load(P/'early_634/params.csv').gap:assert a.max()<7.e-15
d=get('decision');assert not d.outer.any() and not d.passed.any() and d.wins.sum()==2
assert d[d.wins>0][['branch','signal','h','wins']].values.tolist()==[['T2019','I',1,1],['T2019','I',5,1]]
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['MR','IR','BR']].rsub(loss.XP,axis=0)*1e6).values,[[1450.75,1940.39,2017.34],[1982.48,996.47,-260.72],[7795.71,11642.42,10640.38],[-12223.17,-10189.49,-8161.62],[-16401.97,-13205.65,-16598.31],[-14060.60,-13871.59,-15475.14]])
t=loss.xs(22,level='h')
check((t.MR-t.MG)*1e6,[2442.78,1138.18])
assert (t.IR<t.IC).all()
check((t.IR-t.IL)*1e6,[934.26,144.30])
assert ((t.BR<t.BL)&(t.BR>t.BU)&(t.BR>t.BC)&(t.BR>t.BG)).all()
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['MR','IR','BR']].rsub(t.XP,axis=0)
 print(y,u.loc['t'])
 assert (u.loc['t']*(1 if y=='2016' else -1)>0).all().all()
 check((u.loc['ticker']>0).sum(),[14,14,14] if y=='2016' else [3,4,2])
 assert (u.loc['month'].IR>0).sum()==(8 if y=='2016' else 6)
 if y=='2018':
  check([u.loc['month'].IR['2018-03'],u.loc['ticker'].IR['SBER'],u.loc['ticker'].IR['IRAO']],[-.016300,-.003633,.000134],6)
 else:assert u.loc['ticker'].idxmin().eq('MTLR').all()
p=p[(p.h==22)&(p.model=='R')]
check(p[(p.z==1)&(p.channel=='I')].groupby('block').mg.max(),[5.71,14.88])
q=p[(p.channel=='M')&(p.z==0)]
assert ((q.uc+q.gd-1).abs()>1.e-10).all()
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
assert (g.up==0).all()
check(g[g.signal=='IR'][['logpart','linear']],[[.198342,-.186700],[.109296,-.123168]],6)
a=external('ledger');a=a[a.h==22]
check(a[a.rule.isin(['XP','MR','IR','BR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.651945,2.589275],[4.645959,2.618520],[4.638348,2.586830],[7.951576,2.669094],[7.950149,2.503388],[7.949468,2.515713],[7.950350,2.504017]],6)
print('PASS')
