from score637 import *
print(hashlib.sha256((P/'deep_637/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'637.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
cov=external('summary');check(cov[cov.h==1][['active','opposite','flat','same']],[[4064,892,239,2933],[4255,746,250,3259]])
p=external('params');p=p[p.h==22]
r=p[p.rule.isin(['MR','IR','RR'])].step
check([min(r),max(r)],[.0200,.0322],4)
check(p[p.rule=='MR'].b0,[-.00715,.01907],5)
d=get('decision');assert not d.outer.any() and not d.passed.any() and not d.wins.any()
l=get('ledger');assert len(l)==1134 and l.n.sum()==1436022 and l.days.sum()*17==1617210
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['MR','IR','RR']].rsub(loss.XP,axis=0)*1e6).values,[[131.75,17.78,36.60],[331.36,-12.18,57.59],[76.50,84.72,33.07],[-238.69,-42.52,61.12],[-1077.34,9.51,-27.07],[188.41,167.60,-35.17]])
t=loss.xs(22,level='h')
assert (loss.IR>loss.IU).all() and (t.IR<t.IL).all() and (t.MR<t.ML).all() and t.MR.iloc[0]>t.ME.iloc[0] and t.MR.iloc[1]>t.MU.iloc[1]
check((t.RR-t.RL).iloc[1]*1e6,86.44)
check((loss.MR-loss.ML).loc['2018',5]*1e6,1020.43)
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['MR','IR','RR']].rsub(t.XP,axis=0)*1e6
 print(y,u.loc['t'])
 assert (u.loc['month'].MR>0).sum()==(8 if y=='2016' else 6)
 assert (u.loc['ticker'].MR>0).sum()==(10 if y=='2016' else 12)
 if y=='2018':
  check([u.loc['month'].MR['2018-03'],u.loc['ticker'].IR['MTLR'],u.loc['ticker'].RR['SBER'],u.loc['ticker'].RR['RTKM']],[160.64,261.38,64,-45.11])
  check(u.loc['t'].IR,[178.84,-11.24]);check(u.loc['t'].RR,[96.76,-131.93])
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
check(g[g.signal=='MR'][['linear','logpart']]*1e6,[[-23.96,100.45],[121.47,66.94]])
check([g[g.signal==r].best_v.iloc[k]*1e6 for r,k in [('RR',0),('MR',1),('IR',1)]],[39.95,94.60,150.45])
check(g[g.signal=='IR'][['up','false_up']].iloc[1],[2771,1993])
a=external('ledger');a=a[a.h==22]
check(a[a.rule.isin(['XP','MR','IR','RR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.832862,3.025578],[4.832990,3.026130],[4.833275,3.025930],[7.951576,2.669094],[7.951354,2.669454],[7.951553,2.669173],[7.951583,2.669036]],6)
print('PASS')
