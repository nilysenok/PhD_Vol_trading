from score610 import *
import hashlib
print(hashlib.sha256((P/'deep_610/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a,n=6):
 print(x,a)
 assert abs(round(float(x),n)-a)<1e-12
data=load(D/'ledger610.csv')
win=load(D/'windows610.csv')
grp=load(D/'groups610.csv')
ga=load(D/'gains610.csv')
pr=load(D/'params610.csv')
ct=load(D/'counts610.csv')
dc=load(D/'decision610.csv')
assert len(dc)==18 and dc.outer.sum()==1 and dc.passed.sum()==0
assert (ga.best_s<0).sum()==6
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=pr[(pr.block==y)&(pr.h==22)].set_index('rule')
 dates=win[(win.block==y)&(win.h==22)]
 assert dates.blocks.value_counts().to_dict()=={1:[231,233][j],2:21}
 assert ct[(ct.rule=='DR')&(ct.block==y)&(ct.h==22)].different.sum()==[4284,4318][j]
 for i,r in enumerate(['XP','PL','PR','DR','HR']):
  ck(a.loc[r,22],[[.314174,.302624,.303137,.303122,.302294],[.425923,.435213,.435853,.435918,.441621]][j][i])
 assert a.loc['PL',22]==a.loc['DL',22]==a.loc['HL',22]
 ck(a.loc['HL',22]-a.loc['HR',22],[.000329,-.006408][j])
 for i,k in enumerate('PDH'):
  r=k+'R'
  assert (a.loc['XP',1]>a.loc[r,1])==(k=='P' and not j)
  for t,b in enumerate('ACU'):
   ck((a.loc[k+b,22]-a.loc[r,22])*1e6,[[[.3,-390.5,58.3],[-110.3,-24.4,848.9],[-19.3,-55.3,-398.]],[[-82.7,-45.1,219.],[-4.6,-701.9,292.7],[25.4,84.9,-197.5]]][j][i][t],1)
  if i<2:assert gains.loc[k,'up']==0 and a.loc[r,22]>a.loc['PL',22]
  assert tuple(param.loc[r,['dates','n','rank']])==[(162,2744,6),(490,8320,6)][j]
  assert param.loc[r,'b1']<0
  z=names.XP-names[r];v=z.loc['ticker'];w=z.loc['month']
  print(r,(v>0).sum(),(w>0).sum(),v.idxmax(),v.idxmin())
  assert (v>0).sum()==[[15]*3,[4,6,3]][j][i]
  assert (w>0).sum()==[8,5][j]
  assert (v.idxmax(),v.idxmin())==[('VTBR','MTLR'),('TATN','SBER')][j]
  assert (z.loc['t'][['0','1']]*(1-2*j)>0).all()
 ck(param.loc['DR','b1'],[-.2513,-.2114][j],4)
 d=names.XP-names.DR
 ck(gains.loc['D','linear'],[-.124596,-.101367][j])
 ck(gains.loc['D','logpart'],[.135648,.091371][j])
 ck(gains.loc['D','gain'],[.011052,-.009996][j])
 assert gains.loc['D','cost']==0
 for i,r in enumerate(['XP','DR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.689280],[7.951576,7.945130]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,2.720556],[2.669094,2.525043]][j][i])
 hr=dc[(dc.branch==['full','T2019'][j])&(dc.h==5)&(dc.signal=='H')].iloc[0]
 if j==0:
  ck(d.loc['month','2016-07'],.004911);ck(d.loc['month','2016-10'],-.003860)
  ck(gains.loc['D','best_s'],.000456);ck(gains.loc['D','best_v'],.000456)
  ck(a.loc['XP',5]-a.loc['HR',5],.000584)
  ck(1e6*(a.loc['HA',5]-a.loc['HR',5]),2,0)
  assert (hr.names,hr.wins,hr.outer)==(11,0,True)
 else:
  ck(d.loc['month','2018-03'],-.014491)
  ck(a.loc['HR',5],.467802);ck(a.loc['XP',5],.416263)
  assert hr.names==0
print('PASS')
