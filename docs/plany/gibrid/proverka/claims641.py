from score641 import *
print(hashlib.sha256((P/'deep_641/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'641.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
d=get('decision');assert not d.outer.any() and not d.passed.any() and d.wins.sum()==2
r=d[d.wins>0];assert len(r)==2 and set(r.signal)==set('AD') and (r.branch=='T2019').all() and (r.h==5).all()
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
check(delta,[[4.09,14.25,-36.14],[37.06,23.35,-2.37],[14.97,-135.33,1.30],[4.29,-10.75,-9.73],[-2.08,-37.75,-0.00],[-16.35,-894.03,.07]])
assert delta.DR.iloc[4]<0
p=external('params');p=p[(p.h==22)&p.rule.str.endswith('R')]
check(p[['parent2','final2']],[[.9429144,.0045126],[.6262045,.5033072],[.0040408,.0000559],[.0518647,.0008933],[1.1526690,.9824634],[.0019360,.0000097]],7)
check(p[p.rule=='DR'][['N','positive']],[[161,2263],[489,2031]])
c=c[c.h==22]
check(c[['sorting','cost']]*1e6,[[15.50,.53],[-75.82,59.51],[1.31,.01],[-16.25,.10],[-775.76,118.27],[.07,0]])
assert abs(c.level).max()<1.e-12
check(c[['between','within']].iloc[0]*1e6,[20.42,-4.92])
assert (c[['between','within']].iloc[3]<0).all()
t=loss.xs(22,level='h')*1e6
check([t.HG.iloc[0]-t.HR.iloc[0],t.HC.iloc[0]-t.HR.iloc[0],t.HR.iloc[0]-t.HL.iloc[0]],[85.08,.85,4.67])
h1=loss.loc['2018',1]
assert h1.HR>h1.HL and h1.HR>h1.HC
check(t.AE-t.AR,[12.76,36.18]);check(t.AR-t.AC,[3.03,.69])
check((t.DR-t.DG).iloc[1],6.88)
assert t.DR.iloc[1]>max(t.DC.iloc[1],t.DL.iloc[1])
for y in ['2016','2018']:
 u=names(y,22);print(y,u.loc['t'])
 assert (u.loc['t'].AR<0).all()
 assert (u.loc['ticker'].DR>0).sum()==5
 if y=='2018':
  assert (u.loc['ticker'].HR>0).sum()==3
  assert (u.loc['month'].AR>0).sum()==1
  assert (u.loc['month'].DR>0).sum()==5
  check([u.loc['month'].AR['2018-07'],u.loc['ticker'].AR['AFLT']],[-345.49,-180.68])
  check(u.loc['t'].DR,[.27,-.20])
 else:
  assert (u.loc['month'].HR>0).sum()==5 and (u.loc['month'].DR>0).sum()==7
  assert (u.loc['t'].DR>0).all()
  check(u.loc['month'].HR['2016-09'],13.91)
check(g[g.signal=='DR'].best_v.iloc[1]*1e6,.35)
check(g[g.signal=='AR'][['up','false_up']].iloc[1],[1796,1282])
check(g[g.signal=='AR'].cost.iloc[1]*1e6,-1670.60)
check(a[a.rule.isin(['XP','HR','AR','DR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.833390,3.026493],[4.833439,3.025774],[4.833424,3.026211],[7.951576,2.669094],[7.951600,2.669154],[7.953491,2.670198],[7.951576,2.669094]],6)
print('PASS')
