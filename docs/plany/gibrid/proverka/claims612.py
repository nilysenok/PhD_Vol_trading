from score612 import *
import hashlib
print(hashlib.sha256((P/'deep_612/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a,n=6):
 print(x,a)
 assert abs(round(float(x),n)-a)<1e-12
data=load(D/'ledger612.csv')
win=load(D/'windows612.csv')
grp=load(D/'groups612.csv')
ga=load(D/'gains612.csv')
pr=load(D/'params612.csv')
ct=load(D/'counts612.csv')
dc=load(D/'decision612.csv')
assert len(dc)==18 and dc.outer.sum()==0 and dc.passed.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=pr[(pr.block==y)&(pr.h==22)].set_index('rule')
 for i,r in enumerate(['XP','RL','RR','JR','HR']):
  ck(a.loc[r,22],[[.314174,.316854,.316971,.317035,.316855],[.425923,.423543,.423516,.423492,.423542]][j][i])
 for i,k in enumerate('RJH'):
  r=k+'R'
  for b,t in enumerate('FLCU'):
   ck((a.loc[k+t,22]-a.loc[r,22])*1e6,[[[-25.8,-116.8,3.5,-45.2],[-100.6,-180.5,-131.5,-3.1],[-.6,-.8,-1.2,-.6]],[[-39.1,26.9,158.9,-6.6],[-6.,50.7,-160.3,129.7],[.2,.8,-.5,.2]]][j][i][b],1)
  assert a.loc[r,1]<a.loc['XP',1]
  assert (a.loc[r,5]<a.loc['XP',5])==bool(j)
  if i<2:assert a.loc[r,1]>a.loc[k+'F',1]
  assert (param.loc[r,'dates'],param.loc[r,'rank'])==([204,532][j],5)
  v=names.XP-names[r]
  u=v.loc['ticker']
  assert (u>0).sum()==[7,14][j] and u.idxmin()=='MTLR'
 d=names.XP-names.JR
 assert (d.loc['month']>0).sum()==[4,8][j]
 ck(param.loc['JR','b0'],[-.225453,-.211403][j])
 ck(param.loc['JG','b5'],[.384803,.144013][j])
 ck(a.loc['JG',22]-a.loc['JR',22],[.110534,.001761][j])
 ck(d.loc['t','0'],[-.003594,-.001156][j]);ck(d.loc['t','1'],[.000733,.003586][j])
 for i,r in enumerate(['XP','JR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.830306],[7.951576,7.939933]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,2.970643],[2.669094,2.607023]][j][i])
 v=gains.loc['J']
 ck(v.linear,[-.002861,.002430][j]);ck(v.logpart,0.)
 ck(v.cost,[-.010405,-.008714][j]);ck(v.pos,[.017880,.022630][j]);ck(v.neg,[-.020741,-.020200][j])
 assert (v.false_up,v.up)==[(1619,2194),(1413,2086)][j]
 if j==0:
  assert d.loc['ticker'].idxmax()=='LSRG'
  ck(d.loc['ticker','LSRG'],.001122);ck(d.loc['month','2016-11'],.000853);ck(d.loc['month','2016-08'],-.001789)
 else:
  ck(d.loc['ticker','MTLR'],-.003049);ck(d.loc['ticker','SBER'],.002176)
  ck(d.loc['month','2018-06'],.001213);ck(d.loc['month','2018-03'],-.002612)
  ck(v.best_s,.001008);ck(v.best_v,.001008);ck(v.gain,.002430)
  ck(a.loc['JL',22]-a.loc['JR',22],.000051)
assert dc[dc.h==22].wins.max()==2
for i,n in enumerate([42,79,118,162],1):
 z=pr[(pr.block=='2015Q'+str(i))&(pr.h==22)]
 assert len(z)==36 and z.dates.eq(n).all()
for src in (D/'freeze612.csv',P/'early_612/ledger.csv'):
 z=load(src)
 t=z[z.block.str.contains('Q')].pivot(index=['branch','block','h'],columns='rule',values='sha256')
 for k in 'RJH':
  for r in ['B','XP']+[k+t for t in 'FLCUG']:
   assert (t[k+'R']!=t[r]).all()
print('PASS')
