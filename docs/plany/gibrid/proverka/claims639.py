from score639 import *
print(hashlib.sha256((P/'deep_639/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'639.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
p=external('params');p=p[(p.h==22)&(p.rule=='HR')]
check(p.theta,[.028595,-.011771],6)
check(p.clipped,[17,0])
d=get('decision');assert not d.outer.any() and not d.passed.any() and not d.wins.any()
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
check((loss[['HR','AR','DR']].rsub(loss.XP,axis=0)*1e6).values,[[-1528.06,-166.84,-209.61],[-336.14,-166.83,-57.36],[153.91,-66.32,3.24],[-749.35,-283.33,-328.86],[-88.25,130.80,-17.89],[124.03,-841.61,-55.77]])
t=loss.xs(22,level='h')
assert (loss.AR>loss.AC).all() and (loss.DR<loss.DL).tolist()==[True]*3+[False]*3
check((t.HU-t.HR)*1e6,[153.85,123.96])
check((t.HR-t.HE).iloc[1]*1e6,4970.88)
check(1e6*(t.HC-t.HR),[45.08,-714.30])
for y in ['2016','2018']:
 b=get('groups')
 t=b[(b.block==y)&(b.h==22)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 u=t[['HR','AR','DR']].rsub(t.XP,axis=0)*1e6
 print(y,u.loc['t'])
 assert (u.loc['ticker'].HR>0).sum()==(10 if y=='2016' else 8)
 assert (u.loc['t'].HR>0).tolist()==([False,True] if y=='2016' else [True,False])
 check(u.loc['month'].HR[y+'-07'],459.38 if y=='2016' else 436.33)
 if y=='2018':
  check([u.loc['month'].AR['2018-03'],u.loc['ticker'].AR['MTLR']],[-484.53,-133.79])
  assert (u.loc['t'].AR<0).all() and (u.loc['ticker'].AR>0).sum()==2
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
check(g[g.signal=='HR'].best_v*1e6,[437.81,348.15])
check(g[g.signal=='DR'].best_v.iloc[0]*1e6,3.68)
a=external('ledger');a=a[a.h==22]
check(a[a.rule.isin(['XP','HR','AR','DR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.834592,3.011722],[4.833416,3.026471],[4.833266,3.02615],[7.951576,2.669094],[7.952564,2.670968],[7.954701,2.67367],[7.951714,2.669173]],6)
c=external('decomposition')
check(c[c.h==22][['level','sorting','cost','within','between']]*1e6,[[1469.55,-613.28,702.36,-573.78,-39.50],[-10.57,-18.26,37.49,-7.49,-10.77],[1.17,3.09,1.01,-2.35,5.44],[51.73,178.27,105.97,170.01,8.26],[86,-789.50,138.11,-813.51,24.01],[-.44,-49.16,6.17,-56.13,6.97]])
print('PASS')
