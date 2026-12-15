from score636 import *
print(hashlib.sha256((P/'deep_636/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'636.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
cov=external('opened')
check(cov.groupby('block').ready.sum(),[4242,4317])
p=external('params');p=p[p.h==22]
check(p.groupby('block').N.max(),[161,489])
check(p[p.rule.isin(['HR','AR'])].step,[.000228,.000339,.001564,.002565],6)
d=get('decision');assert not d.outer.any() and not d.passed.any() and not d.wins.any()
l=get('ledger');assert len(l)==1134 and l.n.sum()==1436022 and l.days.sum()*17==1617210
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['HR','AR','DR']].rsub(loss.XP,axis=0)*1e6).values,[[-.0053,.0015,-.1331],[-.0026,-.0007,-.0481],[.0014,-.0038,.0527],[.0122,.5104,-1.8373],[.2936,1.4482,.9713],[.1331,.8581,-.2244]],4)
t=loss.xs(22,level='h')
check([(t.HR-t.HE).iloc[1]*1e6,(t.AR-t.AE).iloc[1]*1e6],[118.4227,22.2995],4)
assert (t.AL<t.AR).tolist()==[True,False] and (t.DL>t.DR).tolist()==[True,False]
states=[]
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['HR','AR','DR']].rsub(t.XP,axis=0)*1e6
 print(y,u.loc['t'])
 assert (u.loc['month'].HR>0).sum()==(3 if y=='2016' else 7)
 assert (u.loc['month'].DR>0).sum()==(9 if y=='2016' else 6)
 states.append(np.sign(u.loc['t'].DR.values))
 assert states[-1].prod()==-1
 if y=='2018':
  check([u.loc['month'].AR['2018-04'],u.loc['ticker'].AR['MTLR'],u.loc['ticker'].AR['MOEX'],u.loc['month'].DR['2018-03'],u.loc['ticker'].DR['MTLR']],[.3559,.1264,-.0513,-.82,-.8298],4)
  assert (u.loc['t'][['HR','AR']]>0).all().all() and (u.loc['month'].AR>0).sum()==9
  assert (u.loc['ticker'].AR>0).sum()==16
 else:assert (u.loc['t'].AR<0).all()
assert (states[0]==-states[1]).all()
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
check(g[g.signal=='HR'].best_v.iloc[0]*1e6,.0045,4)
check(g[g.signal=='AR'][['linear','logpart','best_v']].iloc[1]*1e6,[-.7544,1.6124,.3842],4)
check(g[g.signal=='AR'][['up','false_up']].iloc[1],[2429,1701])
a=external('ledger');a=a[a.h==22]
check(a[a.rule.isin(['XP','HR','AR','DR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.833426,3.026214],[4.833426,3.026214],[4.833426,3.026213],[7.951576,2.669094],[7.951575,2.669093],[7.951573,2.669089],[7.951576,2.669094]],6)
print('PASS')
