from score629 import *
import hashlib
print(hashlib.sha256((P/'deep_629/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger629.csv')
w=load(D/'params629.csv')
grp=load(D/'groups629.csv')
ga=load(D/'gains629.csv')
dc=load(D/'decision629.csv').set_index(['branch','h','signal'])
cert=load(D/'certificates629.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert dc.outer.sum()==1 and dc.wins.sum()==1
assert dc.loc[('T2019',1,'J'),'outer'] and dc.loc[('T2019',5,'J'),'wins']==1
assert data.n.sum()==1162494 and len(data)==918 and (data.days*17).sum()==1309170
for t in 'RC':
 part=cert[cert.rule.str.endswith(t)]
 assert part.delta.max()<0 and len(part)==288
q=w[(w.N>=22)&w.rule.str.endswith('Q')]
z=q[q.norm==0]
assert len(z)==46 and len(q)==144
assert z.rule.value_counts().to_dict()=={'VQ':15,'JQ':23,'DQ':8}
panel=data.pivot(index=['branch','block','h'],columns='rule',values='loss')
vals=[]
for e in z.itertuples():
 a=panel.loc[(e.branch,e.block,e.h)]
 assert a[e.rule]==a.XP
 vals.append(a.XP-a[e.rule[0]+'M'])
assert sum(v>0 for v in vals)==25 and sum(v<0 for v in vals)==21
for t,block,count in [('VQ','2018',476),('JQ','2016Q1',148),('DQ','2016Q3',226)]:
 r=z[(z.rule==t)&(z.branch=='T2019')&(z.h==22)].iloc[0]
 assert (r.block,r.N)==(block,count)
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index(['parent','signal'])
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 for k,t in enumerate('VJD'):
  for i,h in enumerate([1,5,22]):
   ck((a.loc['XP',h]-a.loc[t+'R',h])*1e6,[[[24.846,3.058,449.013],[15.701,12.716,336.089],[22.917,-.203,103.431]],[[94.915,36.465,-405.736],[-49.181,-14.791,-37.731],[72.118,27.475,.211]]][j][i][k],3)
 d=names.XP-names.VR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[14,12][j] and (mo>0).sum()==[9,6][j] and (d.loc['t'][['0','1']]>0).all()
 g=gains.loc[('XP','VR')]
 ck((a.loc['VR',22]-a.loc['VM',22])*1e6,[5.497,10.400][j],3)
 ck((a.loc['DR',22]-a.loc['DM',22])*1e6,[1003.476,-453.230][j],3)
 ck(param.loc['DR','t0'],[.009338,.000024][j])
 if j:
  print('VC difference',a.loc['VC',22]-a.loc['VR',22])
  ck(u['RTKM']*1e6,19.642,3);ck(u['AFLT']*1e6,-10.273,3)
  ck(mo['2018-03']*1e6,40.485,3)
  assert (g.up,g.false_up)==(1910,1359)
  d=names.XP-names.JR
  assert (d.loc['ticker']>0).sum()==13 and (d.loc['month']>0).sum()==8
  z=gains.loc[('XP','JR')]
  ck(z.best_v*1e6,22.236,3);ck(d.loc['month']['2018-03']*1e6,26.913,3)
  ck(z.cost*1e6,-72.648,3)
  assert a.loc['JM',5]-a.loc['JR',5]>.0002
  d=names.XP-names.DR;u=d.loc['ticker']
  assert (u>0).sum()==6 and d.loc['t']['0']*d.loc['t']['1']<0
  z=gains.loc[('XP','DR')]
  ck(z.best_v*1e6,4.578,3);ck(z.linear*1e6,-1.862,3);ck(z.logpart*1e6,2.073,3)
 for i,r in enumerate(['XP','VR','DR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.833267,4.832239],[7.951576,7.951498,7.951584]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.026078,3.024069],[2.669094,2.668983,2.669094]][j][i])
assert not errors,errors
print('PASS')
