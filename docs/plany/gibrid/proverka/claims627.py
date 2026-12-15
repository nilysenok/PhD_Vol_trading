from score627 import *
import hashlib
print(hashlib.sha256((P/'deep_627/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger627.csv')
w=load(D/'params627.csv')
grp=load(D/'groups627.csv')
ga=load(D/'gains627.csv')
dc=load(D/'decision627.csv')
jnt=load(D/'joint627.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert data.n.sum()==1367640 and len(data)==1080 and (data.days*17).sum()==1540200
assert len(jnt)==162
assert len(jnt[jnt.block=='2015Q1'])==18 and not jnt[jnt.block=='2015Q1'].win.any()
for flag,n,nw,nf in [(True,144,73,0),(False,18,11,3)]:
 g=jnt[jnt.q==flag]
 assert (len(g),g.win.sum(),g.full.sum())==(n,nw,nf)
assert set(zip(jnt[jnt.full].block,jnt[jnt.full].h,jnt[jnt.full].t))=={('2018',1,'J'),('2018',1,'D'),('2018',5,'D')}
for t,n in zip('RCM',[142,144,102]):
 a=w[(w.N>0)&w.rule.str.endswith(t)]
 assert len(a)==144 and (a[['l0','l1','l2']].max(1)<0).sum()==n
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index(['parent','signal'])
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 for k,t in enumerate('VJD'):
  for i,h in enumerate([1,5,22]):
   ck((a.loc['XP',h]-a.loc[t+'R',h])*1e6,[[[25.650,2.626,-.762],[0,23.301,-4.122],[32.555,-.347,1272.959]],[[92.637,33.970,22.711],[-110.035,-253.355,59.848],[114.577,21.905,-691.930]]][j][i][k],3)
 for k,t in enumerate('VD'):
  for i,s in enumerate(['T','OR']):
   ck((a.loc[s,22]-a.loc[t+'TO'[i],22])*1e6,[[[72.080,35.354],[1882.657,1246.762]],[[141.075,120.803],[-91.105,-754.502]]][j][k][i],3)
 d=names.XP-names.VR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[15,12][j] and (mo>0).sum()==[10,7][j]
 g=gains.loc[('XP','VR')]
 ck(g.best_v*1e6,[14,38][j],0)
 assert (g.up,g.false_up)==[(1809,1359),(1879,1341)][j]
 ck(g.cost,[-.000119,-.000224][j])
 if j:
  ck(u['HYDR']*1e6,24.353,3);ck(u['AFLT']*1e6,-15.958,3)
  assert u.idxmax()=='HYDR' and u.idxmin()=='AFLT' and (d.loc['t'][['0','1']]>0).all()
 ck((a.loc['VR',22]-a.loc['VM',22])*1e6,[39.988,112.114][j],3)
 assert a.loc['JC',22]<a.loc['JR',22]
 p=param.loc['DR']
 ck(p.norm/(2*p.N),[.008808,.004428][j])
 ck(-max(p.l0,p.l1,p.l2)/p.N,[.001929,.001338][j])
 ck(p.t0,[.112244,.163195][j]);ck(p.t1,[-.006405,-.003187][j])
 z=gains.loc[('XP','DR')];assert z.up==0
 if j:
  ck(z.logpart,.014147525,9);ck(z.linear,-.014839455,9)
  d=names.XP-names.DR;u=d.loc['ticker'];mo=d.loc['month']
  assert d.loc['t']['0']<d.loc['t']['1']<0 and (u>0).sum()==9
  ck(u['SBER']*1e6,-333.973,3);ck(u['TATN']*1e6,80.034,3)
  assert mo['2018-03']*mo['2018-04']<0
 for i,r in enumerate(['XP','VR','DR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.833170,4.819074],[7.951576,7.951416,7.949114]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.026014,3.000461],[2.669094,2.668845,2.644689]][j][i])
assert not errors,errors
print('PASS')
