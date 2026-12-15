from score621 import *
import hashlib
print(hashlib.sha256((P/'deep_621/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger621.csv')
w=load(D/'params621.csv')
grp=load(D/'groups621.csv')
ga=load(D/'gains621.csv')
dc=load(D/'decision621.csv')
assert len(dc)==18 and dc.outer.sum()==2 and dc.passed.sum()==0 and dc[dc.outer].wins.sum()==0
assert data.n.sum()==1504404 and len(data)==1188 and (data.days*17).sum()==1694220
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 assert (param.active==[159,484][j]).all()
 for i,r in enumerate(['XP','OR','Z','A','VF','VR','DF','DR','RF','RR']):
  ck(a.loc[r,22],[[.314174,.313879,.311383,.309254,.301102,.301109,.308854,.308802,.304450,.304286],[.425923,.427188,.428883,.434968,.435115,.434712,.434425,.434639,.436119,.436372]][j][i])
 for k,t in enumerate('VDR'):
  for i,(l,r) in enumerate([('Z',t+'U'),(t+'U',t+'W'),('A',t+'F'),(t+'F',t+'R'),(t+'L',t+'R')]):
   ck((a.loc[l,22]-a.loc[r,22])*1e6,[[[28,2,4],[0,0,0],[8152,400,4804],[-8,52,165],[3741,566,1981]],[[-1,2,-1],[0,0,0],[-147,543,-1150],[403,-215,-253],[-3011,-125,-5710]]][j][i][k],0)
 ck(a.loc['DF',5]-a.loc['A',5],[.001611,.005404][j])
 ck(a.loc['A',1]-a.loc['VF',1],[.001539,.001122][j])
 if j:assert a.loc['XP',1]<a.loc['VF',1]
 ck(param.loc['VR','b1'],[-.111449,-.112702][j])
 d=names.OR-names.VR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[14,2][j] and (mo>0).sum()==[8,5][j]
 assert (d.loc['t'][['0','1']]*(1-2*j)>0).all()
 v=gains.loc['V']
 assert v.best_v<.0008
 ck(v.linear,[-.114731,-.073161][j]);ck(v.logpart,[.127500,.065637][j])
 if j:
  ck(mo['2018-03'],-.010125);ck(mo['2018-04'],.004100)
  for r in 'VDR':assert (names.OR-names[r+'R']).loc['ticker'].idxmin()=='SBER'
 else:
  ck(v.gain,.012769)
  assert u.idxmax()=='LKOH' and u.idxmin()=='OGKB'
  ck(u.max(),.001927);ck(u.min(),-.001267)
 for i,r in enumerate(['OR','VR','DR','RR']):
  ck(m.loc[r,'rmse']*1e4,[[4.827896,4.678434,4.775421,4.723184],[7.952976,7.948812,7.961816,7.956100]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.012524,2.765247,2.910240,2.842658],[2.653100,2.567870,2.659400,2.614039]][j][i])
assert not errors,errors
print('PASS')
