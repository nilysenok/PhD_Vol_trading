from score643 import *
print(hashlib.sha256((P/'deep_643/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'643.csv'))
def external(tag):
 t=get(tag);return t[~t.block.str.contains('Q')]
def check(x,target,d=2):
 print('check',x,target)
 np.testing.assert_array_equal(np.around(np.asarray(x),d),target)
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
check(delta,[[-83.19,-539.18,350.41],[-538.94,-2220.21,-539.22],[-429.51,-879.20,-1136.37],[-88.74,-1616.89,406.59],[671.40,267.03,2293.91],[1223.16,-3174.75,-3812.02]])
d=get('decision');j=d[d.outer]
assert not d.passed.any() and len(j)==1 and (j.iloc[0].to_list()[:5]==['T2019',5,'R',0,True]) and j.names.item()==12
assert get('support').active.sum()==126
e=external('expanded');e=e[e.h==22]
check(e[e.signal.str.endswith('R')][['event','rest','conditional']]*1e6,[[-523.96,-35.14,356.15],[-900.22,-59.14,-426.58],[-404.16,-865.41,-2029.46],[1331.19,-94.21,1430.56],[-3677.37,513.91,-5407.51],[-3868.34,72.38,-4417.89]])
check(e[e.signal=='FU'].conditional.iloc[0]*1e6,881.38)
t=loss.xs(22,level='h')*1e6
check(t.FG-t.FR,[189.91,364.41]);check(t.FU-t.FR,[-316.25,596.05])
c=c[c.h==22].set_index(['block','signal'])
check(c.loc[('2018','FR'),['between_date','within_date','cost','level']]*1e6,[1650.86,432.86,743.54,-117.03])
check(c.loc[('2016','FR'),['sorting','cost','level']]*1e6,[323.94,489.40,-264.05])
check(c.loc[('2018','PR'),'within']*1e6,-2107.39)
p=external('params')
check(p[(p.h==22)&(p.rule=='FR')].groupby('block').clipped.sum(),[0,1])
for y in ['2016','2018']:
 u=names(y,22);print(y,u.loc['t'])
 assert (u.loc['ticker'].FR>0).sum()==(7 if y=='2016' else 12)
 if y=='2016':assert (u.loc['t'].FR<0).all()
 else:
  assert (u.loc['t'].FR>0).all() and (u.loc['month'].FR>0).sum()==8
  assert (u.loc['month'].RR<0).all() and (u.loc['t'].RR<0).all()
  check([u.loc['month'].FR['2018-04'],u.loc['ticker'].FR['RTKM'],u.loc['month'].PR['2018-03']],[638.84,537.96,-3296.51])
check(g[g.signal=='FR'][['best_v','cost']].iloc[1]*1e6,[333.14,-3476.76])
check(g[g.signal=='FR'][['up','false_up']].iloc[1],[1970,1387])
check((loss.RR-loss.RL).loc['2018',1]*1e6,2.13)
check((t.RR-t.RU).loc['2018'],3428.04)
check(a[a.rule.isin(['XP','FR','PR','RR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.838333,3.029911],[4.845838,3.044944],[4.867850,3.032582],[7.951576,2.669094],[7.948570,2.664057],[7.955031,2.667315],[7.961976,2.685780]],6)
print('PASS')
