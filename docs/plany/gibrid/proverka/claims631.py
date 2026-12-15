from score631 import *
print(hashlib.sha256((P/'deep_631/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'631.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
cov=external('summary')
check(cov[['pairs','targets','active','same']].values,[[490,490,4284,4284],[996,996,4318,4318]])
s=get('support')
assert s[(s.block=='2015Q2')&(s.h==22)].prior.tolist()==[24,24]
assert get('decision')[['wins','outer','passed']].sum().sum()==0
l=get('ledger');assert len(l)==1296 and l.n.sum()==1641168 and l.days.sum()*17==1848240
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['MR','IR','BR']].rsub(loss.XP,axis=0)*1e6).values,[[1081.59,-.05,636.54],[1312.88,-.31,827.67],[2056.85,-1.84,636.05],[-1289.90,-.35,-539.88],[-1601.52,-1.05,-831.28],[-976.23,11.28,-654.81]])
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['MR','IR','BR']].rsub(t.XP,axis=0)*1e6
 print(y,u.loc['t'])
 sign=1 if y=='2016' else -1
 assert (u.loc['t'][['MR','BR']]*sign>0).all().all()
 assert (u.loc['ticker'].MR>0).sum()==(15 if y=='2016' else 6)
 assert (u.loc['month'].MR>0).sum()==(8 if y=='2016' else 5)
 if y=='2018':
  assert (u.loc['ticker'].IR>0).sum()==10 and (u.loc['month'].IR>0).sum()==6
  check([u.loc['month'].MR['2018-03'],u.loc['month'].MR['2018-04'],u.loc['month'].IR['2018-03'],u.loc['ticker'].IR['MTLR'],u.loc['ticker'].BR['SBER'],u.loc['ticker'].MR['SBER']],[-1699.09,468.24,16.21,13.17,-194.74,-394.49])
t=loss.xs(22,level='h')
check((t.A-t.MR)*1e6,[-4048.43,1083.49]);check((t.BL-t.BR)*1e6,[689.61,-657.72])
assert ((loss.IR>loss.IE).all() and (loss.loc['2018'].MR>loss.loc['2018'].MW).all())
for r in 'MB':assert ((t[r+'R']>t[r+'G']).tolist()==[True,False])
p=external('params');p=p[p.h==22]
check(p[p.rule=='IR'].step,[.0070,.0095],4)
check(p[p.rule=='MR'].step,[.1354,.1309],4)
check(p[p.rule=='MR'].b0,[-.130818,-.126283],6)
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
assert (g[g.signal=='MR'].up==0).all()
m=g[(g.block=='2018')&(g.signal=='MR')].iloc[0]
i=g[(g.block=='2018')&(g.signal=='IR')].iloc[0]
assert (i.up,i.false_up)==(2039,1445)
check(np.array([m.logpart,m.linear,i.best_s,i.best_v,t.loc['2018'].IL-t.loc['2018'].IR])*1e6,[14360.96,-15337.19,10.72,10.72,-16.55])
a=external('ledger');check(a[(a.h==22)&a.rule.isin(['XP','MR','BR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.812652,2.986249],[4.826351,3.010766],[7.951576,2.669094],[7.949888,2.645381],[7.951380,2.660101]],6)
print('PASS')
