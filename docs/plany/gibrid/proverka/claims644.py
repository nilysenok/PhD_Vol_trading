from score644 import *
print(hashlib.sha256((P/'deep_644/ANALIZ.md').read_bytes()).hexdigest())
def get(tag):return load(D/(tag+'644.csv'))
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
check(delta,[[-8.57,-85.17,-491.44],[-195.22,130.56,-373.30],[98.06,67,-276.50],[559.42,-23.28,214.66],[388.77,-6.28,264.98],[283.83,465.79,-54.60]])
d=get('decision');j=d[d.outer]
assert not d.passed.any() and len(j)==2 and set(zip(j.branch,j.h,j.signal,j.wins))=={('T2019',1,'R',0),('T2019',5,'F',0)}
assert get('support').active.sum()==126
e=external('effect');e=e[(e.h==22)&e.rule.str.endswith('R')]
check(e[['linear','cost','hit','rest']]*1e6,[[-29.84,1.69,-26.47,-5.05],[-6.93,6.23,35.45,-48.61],[-344.16,65.54,-348.86,-60.84],[380.75,83.10,307.78,-10.12],[727.31,250.24,503.36,-26.30],[-37.04,1.50,-34.40,-4.13]])
p=external('params');p=p[p.h==22];assert not p.capped.any()
z=p.groupby(['block','rule'])[['observed','missing']].sum()
check(z.xs('FR',level='rule'),[[3632,80],[3884,16]])
check(z.xs('PR',level='rule').missing,[70,24])
check(z.xs('RR',level='rule').missing,[88,15])
t=loss.xs(22,level='h')*1e6
check([(t.FC-t.FR)['2018'],(t.FG-t.FR)['2018'],(t.FR-t.FE)['2018']],[297.66,162.81,83.66])
check([(t.PC-t.PR)['2018'],(t.PR-t.PU)['2018'],(t.PR-t.PL)['2018'],(t.PR-t.PU)['2016']],[477.07,1163.23,1276.16,142.33])
assert (t.PE-t.PR)['2018']>0
check((loss.RG-loss.RR).loc['2018',1]*1e6,1.01)
c=c[c.h==22].set_index(['block','signal'])
check(c.loc[('2018','FR'),['within_date','between_date']]*1e6,[431.02,-51.31])
check(c.loc[('2016','RR'),['level','sorting','cost']]*1e6,[84.26,-294.98,65.78])
u=names('2018',22)
assert (u.loc['ticker'].FR>0).sum()==9 and (u.loc['ticker'].PR>0).sum()==12
assert (u.loc['month'].FR>0).sum()==8 and (u.loc['month'].PR>0).sum()==7
assert (u.loc['t'].FR>0).all() and (u.loc['t'].RR<0).all()
check([u.loc['ticker'].FR['SBER'],u.loc['month'].FR['2018-07'],u.loc['month'].FR['2018-03']],[250.44,188.09,-284.55])
check([u.loc['month'].PR['2018-03'],u.loc['month'].PR['2018-06'],u.loc['t'].PR['0'],u.loc['t'].PR['1']],[488.47,-505.58,755.69,-289.90])
check(names('2016',22).loc['ticker'].RR['MTLR'],-355.41)
check(g[g.signal=='PR'].cost.iloc[1]*1e6,-2225.27)
check(g[g.signal=='PR'][['up','false_up']].iloc[1],[2141,1518])
check(a[a.rule.isin(['XP','FR','PR','RR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.832286,3.024358],[4.832408,3.024831],[4.833137,3.023930],[7.951576,2.669094],[7.951277,2.667535],[7.951468,2.668908],[7.951772,2.669565]],6)
print('PASS')
