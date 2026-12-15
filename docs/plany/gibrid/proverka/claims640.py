from score640 import *
print(hashlib.sha256((P/'deep_640/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'640.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
d=get('decision');assert not d.outer.any() and not d.passed.any() and d.wins.sum()==2
r=d[d.wins>0];assert len(r)==1 and r.signal.item()=='D' and r.branch.item()=='T2019' and r.h.item()==5
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['HR','AR','DR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['HR','AR','DR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
check(delta,[[-313.23,-3.26,-149.37],[-233.79,24.99,-22.37],[-70.11,-152.27,-.01],[-126.26,-12.31,-355.00],[24.15,-37.12,-.13],[-42.02,-967.67,6.95]])
c=c[c.h==22]
check(c[['sorting','cost','gain']]*1e6,[[50.65,120.76,-70.11],[-78.65,73.61,-152.27],[.45,.47,-.01],[-35.91,6.11,-42.02],[-828.31,139.36,-967.67],[7.18,.22,6.95]])
assert abs(c.level).max()<1.e-8 and abs(c.between_date).max()<1.e-8
p=external('params');p=p[(p.h==22)&p.rule.str.endswith('R')]
check(p.N,[161]*3+[489]*3)
assert not p.clipped.any()
check(p[p.rule=='HR'].rms,[.000104,.0002284],7)
t=loss.xs(22,level='h')
check((t.HR-t.HG)*1e6,[224.02,166.05])
print('HU',1.e6*(t.XP-t.HU))
check((t.DR-t.DE).iloc[1]*1e6,.88)
check(c[c.signal=='AR'][['within','between']].iloc[1]*1e6,[-860.36,32.05])
for y in ['2016','2018']:
 u=names(y,22);print(y,u.loc['t'])
 assert (u.loc['t'].AR<0).all()
 if y=='2018':
  assert (u.loc['ticker'].AR<0).sum()==13
  assert (u.loc['ticker'].DR>0).sum()==9
  assert (u.loc['month'].DR>0).sum()==5
  assert u.loc['month'].AR.sum()<u.loc['month'].AR.min()
  check([u.loc['month'].AR['2018-07'],u.loc['ticker'].DR['MTLR'],u.loc['month'].DR['2018-03']],[-358.7,16.58,17.18])
  check(u.loc['t'].DR,[12.8,-5.85])
check(g[g.signal=='DR'][['best_v','cost']].iloc[1]*1e6,[12.18,-86.98])
check(g[g.signal=='DR'][['up','false_up']].iloc[1],[1966,1401])
check(a[a.rule.isin(['XP','HR','AR','DR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.836248,3.028391],[4.833483,3.025729],[4.833513,3.026245],[7.951576,2.669094],[7.951653,2.669554],[7.953757,2.670415],[7.951557,2.669086]],6)
print('PASS')
