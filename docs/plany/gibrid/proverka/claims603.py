from score603 import *
def ck(a,b,k=6):
 print(a,b)
 assert np.isclose(np.round(a,k),b,rtol=0,atol=1e-14)
l=load(D/'ledger603.csv')
def sel(t):
 a=load(D/(t+'603.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
y=load(D/'decision603.csv').set_index(['branch','h','signal'])
assert not y.passed.any() and len(y)==18
m=load(D/'params603.csv');assert m.ready.sum()==918
f=sel('facets').set_index('block')
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['XP','P','U','D','PUD','A']):
  ck(a.loss[r],[[.314174,.320691,.336908,.313751,.343260,.452693],[.425923,.430558,.440908,.426360,.444914,.441480]][i][j])
 allh=l[l.block==yr].pivot(index='h',columns='rule',values='loss')
 assert (allh.P>allh.XP).all() and (allh.U>allh.XP).all()
 u=(g.XP-g.U).loc[yr];d=(g.XP-g.D).loc[yr]
 assert ((g.XP-g.P).loc[yr,'ticker']>0).sum()==6
 assert a.loss.PE<a.loss.P
 assert (u.loc['ticker']>0).sum()==[1,4][i] and (u.loc['month']>0).sum()==[2,3][i]
 assert (u.loc['t'][['0','1']]<0).all()
 r=p.loc[yr,'U']
 ck(r.cost,[-.039555,-.021327][i]);ck(r.gain,[-.022734,-.014985][i])
 assert a.mae.U>a.mae.XP and a.rmse.U>a.rmse.XP
 ck(p.loc[yr,'D'].gain,[.000423,-.000438][i])
 ck(f.dropU[yr],[-.023132,-.013633][i])
 ck(f.PU[yr],[-.001295,.001000][i])
 ck(f.dropD[yr],[.001460,-.000370][i])
 assert (a.loss.PUD<a.loss.A)==(i==0)
 if i==0:
  assert (r.up,r.false_up)==(1585,1196)
  assert a.loss.UE>a.loss.U and a.loss.DE<a.loss.D
  assert a.mae.D<a.mae.XP and a.rmse.D<a.rmse.XP
  for j,code in enumerate(['XP','U']):
   ck(a.rmse[code]*1e4,[4.8334,5.2337][j],4);ck(a.mae[code]*1e4,[3.0262,3.2133][j],4)
  ck(d.loc['t','0'],.000574);ck(d.loc['t','1'],-.000151)
 else:
  assert (d.loc['month']>0).sum()==8 and y.loc[('T2019',22,'U'),'wins']==0
  ck(d.loc['ticker','SBER'],-.000539)
  ck(allh.XP[5]-allh.D[5],.000660)
  assert tuple(y.loc[('T2019',5,'D'),['names','wins']])==(8,2)
print('PASS')
