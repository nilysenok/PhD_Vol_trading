from score635 import *
print(hashlib.sha256((P/'deep_635/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'635.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
d=get('decision');assert d.outer.sum()==1 and not d.passed.any() and d.wins.sum()==2
assert d[d.outer][['branch','signal','h','wins','names']].values.tolist()==[['T2019','B',1,0,6]]
assert d[d.wins>0][['branch','signal','h','wins']].values.tolist()==[['T2019','I',5,1],['full','I',5,1]]
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['PR','IR','BR']].rsub(loss.XP,axis=0)*1e6).values,[[-10.69,123.06,141.84],[-32.4,39.68,134.66],[-1.57,111.44,132.86],[-53.88,961.09,202.97],[8.52,14.22,-124.27],[465.51,-48.98,17.04]])
t=loss.xs(22,level='h')
check(t.PE-t.PR,[-.010870,.013773],6)
check((t.PG-t.PR)*1e6,[3559.41,-3218.22])
check((t.BR-t.BL).iloc[0]*1e6,126.92)
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['PR','IR','BR']].rsub(t.XP,axis=0)
 sign=1 if y=='2018' else -1
 for z in 'PIB':assert ((loss.loc[y,z+'E']-loss.loc[y,z+'R'])*sign>0).all()
 if y=='2018':
  check([u.loc['month'].PR['2018-03']*1e6,u.loc['ticker'].IR['MTLR']*1e6,u.loc['ticker'].IR['SBER']*1e6],[355.29,145.71,-239.06])
  assert (u.loc['t'].PR>0).all() and (u.loc['month'].PR>0).sum()==9
  assert (u.loc['ticker'].PR>0).sum()==15 and (u.loc['ticker'].IR>0).sum()==10
 else:assert (u.loc['month'].BR>0).sum()==9 and (u.loc['ticker'].BR>0).sum()==13
cal=get('calibration');cal=cal[cal.h==22]
p=cal[cal.channel=='P'];b=cal[cal.channel=='B'];i=cal[cal.channel=='I']
check(p[['hits','alert']],[[53,1510],[55,1465]])
check(p.alert-p.hits,[1457,1410]);check(p.events-p.hits,[69,88]);check(p.n-p.alert,[2400,2479])
check(p[['b0g','b1g']],[[.0302970,.0302974],[.0349564,.0349620]],7)
check(i[['e0u','e1u']],[[.793554,.796368],[1.309087,1.365969]],6)
check(b[['hits','alert']],[[11,465],[13,430]])
e=get('events')
check(e[(e.h==22)&(e.channel=='I')&(e.z==1)].groupby('block')[['events','s1']].sum(),[[32,26.61],[44,130.98]])
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
check(g[g.signal=='PR'][['up','false_up']],[[1510,1090],[1465,1033]])
check(g[g.signal=='PR'].best_v.iloc[1]*1e6,261.57)
check(g[g.signal=='BR'][['linear','logpart','best_v']].iloc[1]*1e6,[-984.07,1001.11,17.11])
a=external('ledger');a=a[a.h==22]
check(a[a.rule.isin(['XP','PR','IR','BR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.833489,3.026372],[4.833235,3.025811],[4.831586,3.022890],[7.951576,2.669094],[7.950765,2.668872],[7.951503,2.669326],[7.951463,2.667299]],6)
print('PASS')
