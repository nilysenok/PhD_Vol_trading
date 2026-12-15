from score632 import *
print(hashlib.sha256((P/'deep_632/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'632.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
cov=external('summary')
check(cov[['records','above','below','flips','flip_days']],[[8330,2016,6084,230,183],[16932,4242,12226,464,362]])
assert (cov.flips/cov.records).between(.027,.028).all() and (cov.active==cov.same).all()
assert get('summary').error.max()<3.e-16 and load(P/'early_632/coverage.csv').error.max()<3.e-16
p=get('params')
assert (p.step==0).sum()==134 and (p.N==0).sum()==132 and external('params').step.min()>0
assert get('decision')[['wins','outer','passed']].sum().sum()==0
l=get('ledger');assert len(l)==1458 and l.n.sum()==1846314 and l.days.sum()*17==2079270
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['MR','IR','BR']].rsub(loss.XP,axis=0)*1e6).values,[[1064.65,.07,.2],[1288.77,.03,.26],[2044.87,.09,-.08],[-1361.19,.40,-.54],[-1659.17,.31,-.29],[-949.14,.11,.03]])
assert ((loss.XP-loss.IR)*1.e6).between(0,.5,inclusive='neither').all()
assert ((loss.IE<loss.IR)&(loss.IZ<loss.IR)).all()
assert (loss.loc['2018'].MW<loss.loc['2018'].MR).all()
d=loss.MZ-loss.MR
assert (d>0).sum()==1
check(d.loc['2018',22]*1e6,27.10)
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['MR','IR','BR']].rsub(t.XP,axis=0)*1e6
 print(y,u.loc['t'])
 sign=1 if y=='2016' else -1
 assert (u.loc['t'].MR*sign>0).all()
 check((u.loc['ticker']>0).sum(),[16,5,1] if y=='2016' else [6,10,13])
 assert (u.loc['month'].MR>0).sum()==(8 if y=='2016' else 5)
 if y=='2018':
  assert (u.loc['month'].IR>0).sum()==8
  check([u.loc['month'].MR['2018-03'],u.loc['month'].MR['2018-04'],u.loc['ticker'].MR['SBER']],[-1598.79,429.07,-383.60])
p=external('params');p=p[p.h==22]
check(p[p.rule=='BR'].step,[.0004,.0004],4)
check(p[(p.block=='2018')&p.rule.isin(['MR','IR'])].step,[.129282,.001764],6)
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
assert (g[g.signal=='MR'].up==0).all()
m=g[(g.block=='2018')&(g.signal=='MR')].iloc[0]
i=g[(g.block=='2018')&(g.signal=='IR')].iloc[0]
assert (i.up,i.false_up)==(1978,1395)
check(np.array([m.logpart,m.linear])*1e6,[13936.49,-14885.63])
a=external('ledger');check(a[(a.h==22)&a.rule.isin(['XP','MR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.812834,2.986258],[7.951576,2.669094],[7.950011,2.646247]],6)
print('PASS')
