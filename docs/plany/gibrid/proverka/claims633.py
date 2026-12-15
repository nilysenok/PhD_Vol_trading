from score633 import *
print(hashlib.sha256((P/'deep_633/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'633.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
cov=external('summary')
assert (cov.known==cov.active).all() and cov.known.tolist()==3*[4284]+3*[4318]
assert (external('opened').O==21).all()
cell=get('cells')
assert len(cell)==16320 and (cell['count']==1).sum()==15504
assert (cell[cell.o<21]['count']==1).all()
assert get('support').feedback.sum()==42
assert get('decision')[['wins','outer','passed']].sum().sum()==0
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['MR','JR','BR']].rsub(loss.XP,axis=0)*1e6).values,[[-4.59,.10,-.82],[-13.44,.14,-.56],[-19.74,-.04,2.16],[-35.73,.56,1.27],[-29.48,1.07,.37],[7.77,.17,9.92]])
t=loss.xs(22,level='h')
check((t.MU-t.MR)*1e6,[-734.32,419.38])
assert np.prod(t.MC-t.MR)<0
assert (t.JL<t.JR).all()
check((t.JR-t.JE).iloc[1]*1e6,8.65)
assert (loss.BL>loss.BR).all() and (t.BG<t.BR).all() and (t.BE<t.BR).all()
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['MR','JR','BR']].rsub(t.XP,axis=0)*1e6
 print(y,u.loc['t'])
 assert (u.loc['t'].BR>0).all()
 assert (u.loc['ticker'].BR>0).sum()==(14 if y=='2016' else 13)
 assert (u.loc['month'].BR>0).sum()==(7 if y=='2016' else 8)
 if y=='2018':
  check([u.loc['month'].MR['2018-03'],u.loc['t'].MR['0'],u.loc['t'].MR['1']],[31.42,15.72,-7.96])
 else:assert (u.loc['t'].MR<0).all()
p=external('params');p=p[(p.h==22)&(p.rule=='JR')]
check(p.step,[.00150,.00306],5)
check(p.norm,[.0331,.0674],4)
check(p.N,[149,477])
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
m=g[(g.block=='2018')&(g.signal=='MR')].iloc[0]
assert (m.up,m.false_up)==(2880,2033)
check(m.best_v*1e6,27.66)
b=g[g.signal=='BR'];assert (b.gain>b.best_v).all()
check(b[['best_v','logpart','linear']]*1e6,[[.20,2.74,-.57],[2.15,8.67,1.25]])
a=external('ledger');a=a[a.h==22]
for col in ['rmse','mae']:assert (a[a.rule=='MR'][col].values>a[a.rule=='XP'][col].values).all()
check(a[a.rule.isin(['XP','BR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.833403,3.026191],[7.951576,2.669094],[7.951551,2.669054]],6)
print('PASS')
