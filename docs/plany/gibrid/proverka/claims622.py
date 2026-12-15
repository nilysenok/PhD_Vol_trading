from score622 import *
import hashlib
print(hashlib.sha256((P/'deep_622/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger622.csv')
w=load(D/'personal622.csv')
grp=load(D/'groups622.csv')
ga=pd.concat([load(D/'gains622.csv'),load(D/'control622.csv')])
dc=load(D/'decision622.csv')
assert len(dc)==18 and dc.passed.sum()==0
assert data.n.sum()==1367640 and len(data)==1080 and (data.days*17).sum()==1540200
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[(w.block==y)&(w.h==22)]
 for i,r in enumerate(['XP','OR','A','G','F','VR','DR','RR']):
  ck(a.loc[r,22],[[.314174,.313879,.304257,.301731,.304150,.304358,.305075,.305500],[.425923,.427188,.440895,.435712,.436857,.436847,.438096,.437234]][j][i])
 ck(gains.loc['G','gain'],[.002526,.005184][j])
 if j:ck(gains.loc['G','best_v'],.004914);ck(-gains.loc['A','gain'],.013707)
 assert gains.loc['F','gain']<0
 for t in 'FVDR':ck(gains.loc[t,'logpart'],0.)
 for k,t in enumerate('VDR'):
  for i,h in enumerate([1,5,22]):
   ck((a.loc['F',h]-a.loc[t+'R',h])*1e6,[[[-19,-211,-347],[19,-388,-562],[-208,-926,-1350]],[[164,326,-186],[-106,-659,250],[11,-1239,-376]]][j][i][k],0)
  if j or t!='V':assert a.loc[t+'R',22]>a.loc[t+'C',22]
 if j:assert a.loc['VR',22]>a.loc['VL',22]
 assert (a.loc['VR']<a.loc['VK']).all()
 ck(a.loc['VK',22]-a.loc['VR',22],[.002820,.001071][j])
 d=names.F-names.VR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[9,10][j] and (mo>0).sum()==[6,8][j]
 assert u['SBER']>0 and d.loc['t'][str(1-j)]<0
 assert ((names.F-names.DR).loc['t'][['0','1']]<0).all()
 if j:
  ck(gains.loc['V','best_v'],.000132)
  ck(u['SBER'],.000293);ck(u['AFLT'],-.000329)
  v=gains.loc['V'];assert (v.up,v.false_up)==(1640,1088);ck(-v.cost,.001083)
  assert m.rmse['G']<m.rmse['A']
  ck(m.mae['A']*1e4,2.534443)
 else:ck((names.F-names.RR).loc['ticker']['MTLR'],-.000646)
 for i,r in enumerate(['G','F','VR']):
  ck(m.loc[r,'rmse']*1e4,[[4.649301,4.651686,4.652588],[7.947661,7.950496,7.950997]][j][i])
  ck(m.loc[r,'mae']*1e4,[[2.637364,2.645762,2.646008],[2.554001,2.566584,2.566381]][j][i])
 z=param[param.rule=='VR'];other=param[param.rule=='VK']
 ck(z['info'].median(),[147.89,497.68][j],2)
 ck(z.a.min(),[-.049707,-.037887][j]);ck(z.a.max(),[.039991,.029619][j])
 print('ranges VR VK',np.ptp(z.a.to_numpy()),np.ptp(other.a.to_numpy()))
 assert np.ptp(z.a.to_numpy())<np.ptp(other.a.to_numpy())
assert not errors,errors
print('PASS')
