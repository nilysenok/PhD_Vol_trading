from score642 import *
print(hashlib.sha256((P/'deep_642/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'642.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
d=get('decision');assert not d.outer.any() and not d.passed.any() and d.wins.max()==1
l=get('ledger');assert len(l)==1242 and l.n.sum()==1572786 and l.days.sum()*17==1771230
loss=external('ledger').pivot(index=['block','h'],columns='rule',values='loss')
delta=(loss[['FR','PR','RR']].rsub(loss.XP,axis=0)*1e6)
print(delta)
b=get('groups')
def names(y,h):
 t=b[(b.block==y)&(b.h==h)&(b.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 return t[['FR','PR','RR']].rsub(t.XP,axis=0)*1e6
g=external('gains')
g=g[(g.h==22)&(g.parent=='XP')]
a=external('ledger');a=a[a.h==22]
c=external('decomposition')
check(delta,[[38.72,3.77,30.54],[59,14.81,42.16],[129.59,80.16,133.19],[-3.16,-22.54,-6.86],[-5.51,2.60,-5.32],[-13.83,-11.28,-16.06]])
for p in (get('params'),load(P/'early_642/params.csv').rename(columns={'lo':'low','hi':'high'})):
 p=p[(p.h==22)&p.rule.str.endswith('R')&~p.block.str.contains('Q')]
 span=p.high-p.low
 print('span',len(p),span.max(),span.min())
 assert len(p)==102 and span.max()<1.e-12 and span.min()>=0
cal=external('probability')
cal=cal[(cal.h==22)&cal.rule.str.endswith('R')]
check(cal[['actual','expected','brier','static']],[[.864962,.910734,.118797,.118388],[.767008,.897685,.195722,.194678],[.818414,.934438,.161652,.160275],[.904158,.901063,.086715,.086737],[.848884,.844692,.128273,.1283],[.897819,.884334,.091841,.091932]],6)
check(cal[cal.rule=='PR'][['raised','wrong']],[[3910,911],[3480,538]])
assert g[g.signal=='FR'].up.iloc[0]==0 and a[a.rule=='PR'].n.iloc[0]==3910
assert (cal.brier>cal.static).tolist()==[True]*3+[False]*3
c=c[c.h==22]
check(c[['level','sorting','cost']]*1e6,[[123.35,6.70,.46],[76.54,3.84,.23],[141.23,-7.28,.75],[-10.20,-3.58,.04],[-12.71,1.48,.04],[-4.34,-11.69,.04]])
print('within',c.within.abs().max())
assert abs(c.within).max()*1e6<.005
t=loss.xs(22,level='h')*1e6
check(t.FU-t.FR,[41.86,-5.42])
assert (t.PU<t.PR).all()
check(t.RG-t.RR,[13.20,.27])
check((t.RR-t.RE).iloc[1],29.50)
for y in ['2016','2018']:
 u=names(y,22);print(y,u.loc['t'])
 assert (u.loc['ticker'].RR>0).sum()==(13 if y=='2016' else 7)
 assert (u.loc['month'].RR>0).sum()==(8 if y=='2016' else 6)
 if y=='2016':
  assert (u.loc['t'].RR>0).all()
  check([u.loc['month'].RR['2016-07'],u.loc['ticker'].RR['VTBR']],[39.91,23.57])
 else:
  assert (u.loc['t'].FR<0).all()
  check([u.loc['month'].RR['2018-03'],u.loc['t'].RR['0'],u.loc['ticker'].FR['MTLR']],[-26.72,-17.34,-5.13])
check(g[g.signal=='RR'].best_v.iloc[0]*1e6,3.22)
check(a[a.rule.isin(['XP','FR','PR','RR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.832056,3.023983],[4.832585,3.024706],[4.832005,3.023576],[7.951576,2.669094],[7.951576,2.66879],[7.951542,2.6688],[7.95159,2.668931]],6)
print('PASS')
