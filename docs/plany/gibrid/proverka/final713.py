from review713 import *
import hashlib
doc=(P/'deep_713/ANALIZ.md').read_bytes()
print(hashlib.sha256(doc).hexdigest())
errors=[]
def check(x,target,n=6):
 r=np.array(x)*10**n
 print(r,np.rint(r))
 if not np.array_equal(np.rint(r),target):errors.append((r,target))
w=w.loc[['full','T2019']]
check(w[['XP','SC','VU','AD']],[[262190,262062,262264,262283],[288567,288250,288569,289851],[314174,316224,314301,316368],[378837,379655,378558,380816],[416263,420605,416330,416972],[425923,428545,426178,424276]])
pc=p[p.h==22].pivot(index='rule',columns='block',values=['rmse','mae'])
check(pc.loc[['XP','SC','VU','AD']],[[48334,79516,30262,26691],[48434,79560,30407,26703],[48337,79520,30269,26693],[48309,79509,29994,26712]],8)
g=g[(g.h==22)&(g.parent=='XP')].set_index(['block','signal'])
d=d[d.h==22].set_index(['block','signal'])
check(d.loc[('2018','SC'),['gain','sorting','within','cost']],[-2622,-2264,-2244,350])
check(w.xs(22,level='h')[['ST','VD','VT','AT']],[[316488,315141,314626,314133],[428791,424392,427620,425925]])
for yr in ('2016','2018'):
 m=s[(s.block==yr)&(s.h==22)&(s.channel=='V')].excess
 assert (m.sum(),m.min(),m.max())==((30,0,5) if yr=='2016' else (161,3,20))
 a=v[(v.block==yr)&(v.h==22)&(v.channel=='A')].damp
 check([a.min(),a.max()],[664,785] if yr=='2016' else [897,924],3)
 t=c[(c.block==yr)&(c.h==22)&(c.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
 y=t.XP-t.SC;z=t.XP-t.AD
 assert (y.xs('t')<0).all() and (y.xs('ticker')>0).sum()==3 and (y.xs('month')>0).sum()==(4 if yr=='2016' else 6)
 assert (z.xs('t')*(1 if yr=='2018' else -1)>0).all()
 if yr=='2018':assert (z.xs('ticker')>0).sum()==8 and (z.xs('month')>0).sum()==6
 assert (z.xs('ticker').idxmax(),z.xs('ticker').idxmin())==(('IRAO','MTLR') if yr=='2016' else ('MTLR','VTBR'))
rec=ext('counts').query('block=="2016" and h==22 and ticker=="ALRS" and rule=="VU"').iloc[0]
assert rec.observed==252 and rec.different==0
r=g.loc['2018','VU'];assert (r.up,r.false_up)==(1275,935)
check([r.cost,r.gain],[-440,-256])
check(d.loc[('2018','AD'),['gain','within','cost','level']],[1647,3310,1549,-224])
check(d.loc[('2016','AD'),'gain'],-2194)
r=g.loc['2018','AD']
print('best',r.best_v,'gain',r.gain,'ratio',100*r.best_v/r.gain)
check(100*r.best_v/r.gain,9703,2)
assert (w.loc['full'].iloc[:2].ST<w.loc['full'].iloc[:2].SC).all() and w.loc[('T2019',1),'VT']<w.loc[('T2019',1),'VU']
assert not load(D/'decision713.csv').outer.any()
assert not errors,errors
print('ALL PASS')
