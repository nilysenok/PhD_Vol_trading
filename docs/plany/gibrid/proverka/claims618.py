from score618 import *
import hashlib
print(hashlib.sha256((P/'deep_618/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a):
 print(x,a)
 if abs(round(float(x),6)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger618.csv')
w=load(D/'weights618.csv')
p=load(D/'history618.csv')
grp=load(D/'groups618.csv')
ga=load(D/'gains618.csv')
dc=load(D/'decision618.csv')
assert len(dc)==18 and dc.outer.sum()==2 and dc.passed.sum()==0 and dc.wins.max()==1
assert load(D/'support618.csv').minimum.min()==2
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[(w.block==y)&(w.h==22)].groupby('rule')[['mean','change']].mean()
 pen=p[(p.block==y)&(p.h==22)]
 print('dates',pen.n0.min(),pen.n0.max(),set(pen.v0))
 assert (pen.n0.min(),pen.n0.max(),set(pen.v0))==[(218,228,{'2015-12-30'}),(722,732,{'2017-12-29'})][j]
 for i,r in enumerate(['XP','G','P','OR','OK','OC','HR','RR','RK','RC']):
  ck(a.loc[r,22],[[.314174,.314174,.322298,.313879,.314451,.316454,.313943,.318993,.320926,.323726],[.425923,.425923,.423182,.427188,.426435,.425269,.427288,.425130,.423729,.423252]][j][i])
 for l in 'ORH':
  for ctrl in ['P',l+'K']:assert (a.loc[l+'R',[1,5]]>a.loc[ctrl,[1,5]]).all()
 if j:assert a.loc['RR',22]>max(a.loc['RC',22],a.loc['RK',22])
 assert param.loc['G','mean']==0
 assert load(D/'freeze618.csv').query("block==@y and h==22 and rule in ['XP','G']").sha256.nunique()==1
 for i,r in enumerate(['OR','HR','RR']):
  ck(param.loc[r,'mean'],[[.075383,.066073,.392763],[.161385,.160186,.582602]][j][i])
 for i,r in enumerate(['OR','RR']):ck(param.loc[r,'change'],[[.076869,.880244],[.198093,.964659]][j][i])
 d=names.XP-names.OR;u=d.loc['ticker'];mo=d.loc['month']
 assert ((u>0).sum(),(u<0).sum(),(u==0).sum())==[(1,2,14),(3,2,12)][j]
 assert (mo>0).sum()==[7,8][j]
 for i,r in enumerate(['XP','OR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.827896],[7.951576,7.952976]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.012524],[2.669094,2.653100]][j][i])
 for i,r in enumerate('OR'):
  v=gains.loc[r]
  ck(-v.cost,[[.000369,.009915],[.001021,.008270]][j][i]);ck(v.linear,[[-.002938,.011217],[-.004939,.012257]][j][i]);ck(v.logpart,[[.003233,-.016036],[.003674,-.011465]][j][i])
  assert (v.false_up,v.up)==[[(86,132),(1941,2524)],[(260,367),(1830,2611)]][j][i]
 if j:ck(mo['2018-03'],-.002334);ck(v.best_v,.000389);ck(v.gain,.000792)
 ck(u['OGKB'],[.000687,.000416][j]);ck(u['MTLR'],[-.000392,-.001533][j]);ck(u.sum(),[.000295,-.001265][j])
 ck(d.loc['t']['1'],[.000334,.000652][j]);ck(d.loc['t']['0'],[-.000039,-.001917][j])
assert not errors,errors
print('PASS')
