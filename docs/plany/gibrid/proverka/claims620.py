from score620 import *
import hashlib
print(hashlib.sha256((P/'deep_620/ANALIZ.md').read_bytes()).hexdigest())
assert '224 passed' in (P/'deep_620/TEST591_620.txt').read_text()
errors=[]
def ck(x,a,n=3):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger620.csv')
w=load(D/'params620.csv')
p=load(D/'opened620.csv')
grp=load(D/'groups620.csv')
ga=load(D/'gains620.csv')
dc=load(D/'decision620.csv')
assert len(dc)==18 and dc.outer.sum()==0 and dc.passed.sum()==0 and dc.wins.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 for k,h in enumerate([1,5,22]):
  pen=p[(p.block==y)&(p.h==h)]
  print('dates',h,len(pen),pen.j.nunique())
  assert len(pen)==pen.j.nunique()==[252,254][j]
  s=pd.to_datetime(pen.s)
  assert (s-pd.to_datetime(pen.j)).dt.days.median()==[33,33,8][k]
  assert (s-pd.to_datetime(pen.v2)).dt.days.median()==1
  for i,r in enumerate(['MR','IR','RR']):
   ck((a.loc['OR',h]-a.loc[r,h])*1e6,[[[-1.299,-.024,-.443],[2.703,-.371,-.929],[.948,.234,.154]],[[5.286,1.148,1.347],[5.999,1.823,.363],[-8.754,.094,-.188]]][j][k][i])
 ck((a.loc['OR',22]-a.loc['IK',22])*1e6,[.456,-.229][j])
 for i,r in enumerate(['IR','RR']):assert ((names.XP-names[r]).loc['ticker']*17>1e-10).sum()==[[8,7],[10,11]][j][i]
 for i,r in enumerate(['MR','IR']):ck(param.loc[r,'beta'],[[-.009455,-.001518],[-.010749,-.002655]][j][i],6)
 d=(names.OR-names.MR)*1e6;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[10,5][j] and (mo>0).sum()==[6,5][j]
 assert u.idxmax()==['MTLR','MOEX'][j] and u.idxmin()==['NVTK','RTKM'][j]
 ck(u.max(),[.574,1.314][j]);ck(u.min(),[-.436,-2.995][j])
 assert (d.loc['t']['0']>0)==(j==0) and d.loc['t']['1']<0
 v=gains.loc['M']
 ck(v.best_v*1e6,[1.015,3.274][j])
 ck(-v.cost*1e6,[7.203,20.063][j]);ck(v.linear*1e6,[-15.210,10.349][j]);ck(v.logpart*1e6,[16.158,-19.103][j])
 assert (v.false_up,v.up)==[(1030,1393),(1358,1833)][j]
 if j:
  ck(mo['2018-04'],-8.141);ck(gains.loc['I','best_v']*1e6,.220)
  z=(names.OR-names.IR).loc['ticker']*1e6
  ck(z['MTLR'],.458);ck(z['RTKM'],-.552)
 for i,r in enumerate(['OR','MR','IR']):
  ck(m.loc[r,'rmse']*1e4,[[4.827896,4.827882,4.827892],[7.952976,7.953015,7.952975]][j][i],6)
  ck(m.loc[r,'mae']*1e4,[[3.012524,3.012490,3.012517],[2.653100,2.653156,2.653098]][j][i],6)
assert not errors,errors
print('PASS')
