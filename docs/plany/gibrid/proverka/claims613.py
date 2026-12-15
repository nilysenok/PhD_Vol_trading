from score613 import *
import hashlib
print(hashlib.sha256((P/'deep_613/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a,n=6):
 print(x,a)
 assert abs(round(float(x),n)-a)<1e-12
data=load(D/'ledger613.csv')
win=load(D/'windows613.csv')
grp=load(D/'groups613.csv')
ga=load(D/'gains613.csv')
pr=load(D/'params613.csv')
ct=load(D/'counts613.csv')
dc=load(D/'decision613.csv')
assert len(dc)==18 and dc.outer.sum()==1 and dc.passed.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=pr[(pr.block==y)&(pr.h==22)].set_index('rule')
 for i,r in enumerate(['XP','NL','NR','PR','RR']):
  ck(a.loc[r,22],[[.314174,.316469,.316521,.316305,.316461],[.425923,.423957,.423985,.423897,.423964]][j][i])
 for i,k in enumerate('NPR'):
  r=k+'R'
  for b,t in enumerate('FLCUG'):
   ck((a.loc[k+t,22]-a.loc[r,22])*1e6,[[[-20.4,-51.7,-18.5,-22.6,35.5],[.4,164.8,379.8,1.2,37.],[.3,8.1,9.3,-32.4,35.9]],[[2.3,-28.7,1.9,4.1,206.3],[-159.8,59.3,318.9,-2.2,171.7],[17.8,-7.2,13.7,-2.2,199.1]]][j][i][b],1)
  assert ((a.loc['XP']-a.loc[r])*(2*j-1)>0).all()
 ck(param.loc['PR','b4'],[.056680,.063198][j]);ck(param.loc['PR','b5'],[.008629,.019076][j])
 assert (param.loc['PR','rank'],param.loc['PR','dates'])==(6,[161,441][j])
 d=names.XP-names.PR
 u=d.loc['ticker'];w=d.loc['month']
 assert (u>0).sum()==[9,12][j] and (w>0).sum()==[5,7][j]
 assert u.idxmin()=='MTLR' and u.idxmax()==['IRAO','SBER'][j]
 ck(u.max(),[.000930,.001665][j]);ck(u.min(),[-.001899,-.001873][j])
 ck(d.loc['t','0'],[-.002791,-.000578][j]);ck(d.loc['t','1'],[.000660,.002604][j])
 for i,r in enumerate(['XP','PR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.821839],[7.951576,7.940796]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,2.972478],[2.669094,2.616209]][j][i])
 v=gains.loc['P']
 assert abs(v.linear)>abs(v.logpart)
 ck(v.cost,[-.009724,-.007666][j]);ck(v.pos,[.016122,.018450][j]);ck(v.neg,[-.018253,-.016424][j])
 assert (v.false_up,v.up)==[(1607,2161),(1395,2019)][j]
 if j==0:
  ck(w['2016-08'],-.001482);ck(w['2016-11'],.000523)
 else:
  ck(w['2018-03'],-.001794);ck(w['2018-10'],.000860)
  ck(v.best_s,.000489);ck(v.best_v,.000489);ck(v.gain,.002025)
  ck((a.loc['PR',1]-a.loc['PG',1])*1e6,35.8,1)
  xp=dc[dc.outer].iloc[0]
  assert (xp.branch,xp.h,xp.signal,xp.names,xp.wins)==('T2019',5,'P',12,0)
assert pr[(pr.block=='2015Q1')&(pr.h==22)].dates.eq(34).all()
for src in (D/'freeze613.csv',P/'early_613/ledger.csv'):
 z=load(src)
 t=z[z.block.str.contains('Q')].pivot(index=['branch','block','h'],columns='rule',values='sha256')
 for k in 'NPR':
  for r in ['B','XP']+[k+t for t in 'FLCUG']:
   assert (t[k+'R']!=t[r]).all()
print('PASS')
