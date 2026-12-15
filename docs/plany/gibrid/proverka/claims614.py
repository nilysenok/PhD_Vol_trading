from score614 import *
import hashlib
print(hashlib.sha256((P/'deep_614/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a,n=6):
 print(x,a)
 assert abs(round(float(x),n)-a)<1e-12
data=load(D/'ledger614.csv')
win=load(D/'windows614.csv')
grp=load(D/'groups614.csv')
ga=load(D/'gains614.csv')
pr=load(D/'params614.csv')
ct=load(D/'counts614.csv')
dc=load(D/'decision614.csv')
assert len(dc)==18 and dc.outer.sum()==1 and dc.passed.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=pr[(pr.block==y)&(pr.h==22)].set_index('rule')
 for i,r in enumerate(['XP','Y','JR','MR','IR']):
  ck(a.loc[r,22],[[.314174,.334077,.329693,.329704,.334065],[.425923,.422661,.422841,.423088,.422423]][j][i])
  if i:
   ck(param.loc[r,'consistency'],[[.003299,.002171,.002238,.003233],[.001081,.000816,.000853,.001041]][j][i-1])
   assert tuple(param.loc[r,['dates','pairs','rank']])==([186,506][j],[288,784][j],5 if r in ['Y','IR'] else 6)
   if r in ['Y','IR']:assert abs(param.loc[r,'b5'])<1e-12
 for i,k in enumerate('JMI'):
  r=k+'R'
  for b,t in enumerate('FUOZ'):
   ck((a.loc[k+t,22]-a.loc[r,22])*1e6,[[[-4280.2,-1.1,-14715.2,-891.6],[-3124.,-.3,-14686.5,-744.3],[-1205.1,-.7,-19951.8,-127.2]],[[928.7,1.8,1448.3,613.3],[601.7,.5,1879.1,354.1],[401.,1.3,2850.1,246.9]]][j][i][b],1)
  if i<2 or j==1:assert (a.loc['XP',1]>a.loc[r,1])==(j==0)
  assert (a.loc['XP',5]>a.loc[r,5])==(j==0)
  if j==1:
   q=grp[(grp.block==y)&(grp.h==5)&(grp.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
   assert (q[r]>q.XP).all()
 d=names.XP-names.IR;u=d.loc['ticker'];w=d.loc['month']
 assert (u>0).sum()==[3,10][j] and (w>0).sum()==[2,8][j]
 assert (d.loc['t'][['0','1']]*(2*j-1)>0).all()
 for i,r in enumerate(['XP','IR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.986466],[7.951576,7.954346]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.213322],[2.669094,2.687475]][j][i])
 v=gains.loc['I']
 ck(v.cost,[-.037530,-.019141][j]);ck(v.linear,[.063244,.042048][j]);ck(v.logpart,[-.083136,-.038548][j])
 assert (v.false_up,v.up)==[(2290,3050),(1830,2611)][j]
 if j==0:
  assert (w.idxmax(),w.idxmin(),u.idxmax(),u.idxmin())==('2016-10','2016-07','OGKB','VTBR')
  ck(w.max(),.002280);ck(w.min(),-.005309);ck(u.max(),.001083);ck(u.min(),-.002719)
  ck(a.loc['Y',22]-a.loc['JR',22],.004384)
 else:
  assert a.loc['Y',22]<a.loc['JR',22]
  ck(w['2018-03'],.004042);ck(w['2018-04'],-.003041)
  ck(u['SBER'],.002745);ck(u['MTLR'],-.001243)
  ck(v.best_s,.002147);ck(v.best_v,.002147);ck(v.gain,.003500)
  ck(a.loc['Y',22]-a.loc['IR',22],.000238)
  xp=dc[dc.outer].iloc[0]
  assert (xp.branch,xp.h,xp.signal,xp.names,xp.wins)==('T2019',22,'I',10,1)
  assert dc[(dc.branch=='full')&(dc.h==22)&(dc.signal=='I')].wins.item()==0
for src in (D/'freeze614.csv',P/'early_614/ledger.csv'):
 z=load(src)
 t=z[z.block.str.contains('Q')].pivot(index=['branch','block','h'],columns='rule',values='sha256')
 for k in 'JMI':
  for r in ['B','XP','Y']+[k+t for t in 'FUOZ']:
   assert (t[k+'R']!=t[r]).all()
print('PASS')
