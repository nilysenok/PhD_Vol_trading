from score611 import *
import hashlib
print(hashlib.sha256((P/'deep_611/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a,n=6):
 print(x,a)
 assert abs(round(float(x),n)-a)<1e-12
data=load(D/'ledger611.csv')
win=load(D/'windows611.csv')
grp=load(D/'groups611.csv')
ga=load(D/'gains611.csv')
pr=load(D/'params611.csv')
ct=load(D/'counts611.csv')
dc=load(D/'decision611.csv')
assert len(dc)==18 and dc.outer.sum()==0 and dc.passed.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=pr[(pr.block==y)&(pr.h==22)].set_index('rule')
 budget=load(P/'early_611/budget.csv')
 nonG=budget[(budget.block==y)&~budget.rule.str.endswith('G')]
 G=budget[(budget.block==y)&budget.rule.str.endswith('G')&(budget.h==22)]
 print('maxima',nonG.deviation.max(),G.deviation.max())
 assert nonG.deviation.max()<1.e-15 and np.ceil(G.deviation.max()*1000)==[325,980][j]
 for i,k in enumerate(['XP','BL','BR','AR','VR']):
  ck(a.loc[k,22],[[.314174,.314172,.314193,.314168,.314109],[.425923,.425212,.425223,.425280,.425172]][j][i])
 assert a.loc['BL',22]==a.loc['AL',22]==a.loc['VL',22]
 for i,r in enumerate('BAV'):
  for t,b in enumerate('FCUG'):
   v=[[ [.003,.053,-.0004,30.88],[.016,-.004,.021,-500.79],[.029,-.136,.065,30.88] ],[[.530,1.226,.578,-14.88],[.450,.565,.513,113.03],[-.007,.263,-.018,-14.81]]][j][i][t]
   ck((a.loc[r+b,22]-a.loc[r+'R',22])*1e6,v,2 if t==3 else (4 if j==0 and i==0 and t==2 else 3))
  assert tuple(param.loc[r+'R',['dates','rank']])==([97,279][j],3)
  assert (a.loc[r+'R',5]<a.loc['XP',5])==(j==1 and r=='A')
 assert a.loc['BR',1]<a.loc['XP',1] and a.loc['BR',1]>a.loc[['BF','BG'][j],1]
 ck((a.loc['VL',22]-a.loc['VR',22])*1e6,[63,40][j],0)
 ck((a.loc['VE',22]-a.loc['VR',22])*1e6,[.051,.087][j],3)
 assert ct[(ct.rule=='AR')&(ct.block==y)&(ct.h==22)].active.sum()==[2550,2397][j]
 ck(param.loc['VR','b1'],[-.038460,-.047504][j])
 ck(param.loc['VR','b2'],[-.000632,.000061][j])
 for i,r in enumerate(['XP','VR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.830832],[7.951576,7.949685]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.022264],[2.669094,2.666921]][j][i])
 v=gains.loc['V']
 ck(v.linear,[.000065,.000751][j]);ck(v.cost,[-.000614,-.001211][j])
 assert (v.up,v.false_up)==[(1226,919),(1130,783)][j]
 ck(v.best_s,[.000027,.000389][j]);ck(v.best_v,[.000027,.000389][j])
 assert abs(v.logpart)<1e-6 and -v.cost>v.gain
 d=names.XP-names.VR
 u=d.loc['ticker'];w=d.loc['month']
 assert (u>0).sum()==[12,11][j] and (w>0).sum()==[7,9][j]
 assert u.idxmax()=='OGKB' and u.idxmin()==['MTLR','SBER'][j]
 if j==0:
  assert (w.idxmax(),w.idxmin())==('2016-04','2016-09')
  ck(w.max(),.000077);ck(w.min(),-.000105)
  ck(d.loc['t','0'],-.000040);ck(d.loc['t','1'],.000105)
 else:
  ck(w['2018-03'],.000201)
  assert (d.loc['t'][['0','1']]>0).all()
for i,n in enumerate([0,17,43,69],1):
 z=pr[(pr.block=='2015Q'+str(i))&(pr.h==22)]
 assert len(z)==42 and z.dates.eq(n).all()
 if i<3:assert not z[['b0','b1','b2','b3']].to_numpy().any()
print('PASS')
