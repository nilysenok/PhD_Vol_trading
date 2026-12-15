from score616 import *
import hashlib
print(hashlib.sha256((P/'deep_616/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a):
 print(x,a)
 if abs(round(float(x),6)-a)>1e-12:print("ROUND",x,a,round(float(x),6))
data=load(D/'ledger616.csv')
w=load(D/'weights616.csv')
grp=load(D/'groups616.csv')
ga=load(D/'gains616.csv')
dc=load(D/'decision616.csv')
assert len(dc)==18 and dc.outer.sum()==0 and dc.passed.sum()==0 and dc.wins.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[w.block==y].set_index('h')
 for i,r in enumerate(['XP','M','I','T','P','SR','WR','JR']):
  ck(a.loc[r,22],[[.314174,.331623,.316975,.334077,.322298,.314889,.314887,.314890],[.425923,.424601,.423914,.422661,.423182,.424034,.424034,.424034]][j][i])
 assert param.loc[22,'dates']==[147,467][j]
 ck(param.loc[22,'q1'],[-7.395035,-9.896932][j])
 ck(param.loc[22,'SRm'],[.008721,.003502][j])
 ck(param.loc[22,'SRi'],[.513154,.582852][j])
 assert (param.loc[[1,5],'q1']>0).all()
 for h in [1,5]:
  if not j:assert a.loc['XP',h]>a.loc['SR',h]
  else:
   n=grp[(grp.block==y)&(grp.h==h)&(grp.axis=='ticker')].pivot(index='key',columns='rule',values='dq')
   assert ((n.SR-n.XP)*17>1e-10).sum()=={1:15,5:17}[h]
 assert param['diff'].max()<.00153 and param.loc[22,'diff']<=.00052
 d=names.XP-names.SR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[10,12][j] and (mo>0).sum()==[7,8][j]
 for i,r in enumerate(['XP','SR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.821941],[7.951576,7.943812]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,2.990179],[2.669094,2.629416]][j][i])
 v=gains.loc['S']
 ck(v.cost,[-.006084,-.005438][j]);ck(v.linear,[.000011,.002024][j]);ck(v.logpart,[-.000725,-.000135][j])
 assert (v.false_up,v.up)==[(1605,2167),(1340,1971)][j]
 ck(v.best_s,[.000121,.000547][j])
 ck(mo[['2016-11','2018-10'][j]],[.000448,.000662][j])
 ck(mo[['2016-08','2018-03'][j]],[-.000832,-.001194][j])
 assert u.idxmax()==['LSRG','SBER'][j] and u.idxmin()=='MTLR'
 ck(u.max(),[.000591,.001306][j]);ck(u.min(),[-.000989,-.001440][j])
 ck(d.loc['t']['1'],[.000492,.002093][j]);ck(d.loc['t']['0'],[-.001206,-.000204][j])
print('PASS')
