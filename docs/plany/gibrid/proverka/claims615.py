from score615 import *
import hashlib
print(hashlib.sha256((P/'deep_615/ANALIZ.md').read_bytes()).hexdigest())
def ck(x,a,n=6):
 print(x,a)
 assert abs(round(float(x),n)-a)<1e-12
data=load(D/'ledger615.csv')
win=load(D/'windows615.csv')
grp=load(D/'groups615.csv')
ga=load(D/'gains615.csv')
pr=load(D/'params615.csv')
ct=load(D/'counts615.csv')
dc=load(D/'decision615.csv')
assert len(dc)==18 and dc.outer.sum()==0 and dc.passed.sum()==0
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index('signal')
 param=pr[(pr.block==y)&(pr.h==22)].set_index('rule')
 for i,r in enumerate(['XP','Y','MR','IR','BR']):
  ck(a.loc[r,22],[[.314174,.334077,.332964,.334004,.334077],[.425923,.422661,.422829,.422571,.422660]][j][i])
 for i,h in enumerate([1,5,22]):
  for b,t in enumerate(['Y','IC','XP']):
   ck((a.loc[t,h]-a.loc['IR',h])*1e6,[[[132.1,132.8,644.2],[141.3,138.5,2014.8],[73.3,72.2,-19830.0]],[[101.1,99.8,-23681.7],[251.7,250.6,-49726.3],[89.5,88.7,3351.6]]][j][i][b],1)
 ck(a.loc['S',22]-a.loc['IR',22],[-.004311,.000270][j])
 ck(a.loc['IF',22]-a.loc['IR',22],[-.001638,.000362][j])
 ck(1e6*(a.loc['IU',22]-a.loc['IR',22]),[.244,-.033][j],3)
 ck(a.loc['Y',22]-a.loc['MR',22],[.001113,-.000168][j])
 assert abs(a.loc['Y',22]-a.loc['BR',22])<1.e-6
 tbl=load(D/'diagnostics615.csv')
 tab=tbl[(tbl.block==y)&(tbl.h==22)].set_index(['signal','rule'])
 for i,k in enumerate('MIB'):
  for idx,r in enumerate(['Y',k+'R']):
   ck(tab.loc[(k,r),'exact'],[[[.643950,.619043],[.382356,.267909],[.031256,.031248]],[[.641927,.599845],[.304359,.177242],[.022163,.022135]]][j][i][idx])
  if j==1:
   assert tuple(dc[(dc.branch=='T2019')&(dc.signal==k)&(dc.h!=22)].names)==(1,0)
 ck(tab.loc[('I','IR'),'linear'],[.267247,.177227][j])
 ck(tab.loc[('I','IR'),'mean'],[.003865,.000933][j])
 ck(tab.loc[('I','IR'),'maximum'],[.072257,.041412][j])
 d=names.XP-names.IR;u=d.loc['ticker'];w=d.loc['month']
 assert (u>0).sum()==[3,10][j] and (w>0).sum()==[2,8][j]
 assert (d.loc['t'][['0','1']]*(2*j-1)>0).all()
 for i,r in enumerate(['XP','IR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.987122],[7.951576,7.954723]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.214044],[2.669094,2.687814]][j][i])
 v=gains.loc['I']
 ck(v.cost,[-.037359,-.018721][j]);ck(v.linear,[.063276,.041784][j]);ck(v.logpart,[-.083106,-.038432][j])
 assert (v.false_up,v.up)==[(2291,3058),(1839,2631)][j]
 if j==0:
  assert (w.idxmax(),w.idxmin(),u.idxmax(),u.idxmin())==('2016-10','2016-07','OGKB','VTBR')
  ck(w.max(),.002303);ck(w.min(),-.005302);ck(u.max(),.001067);ck(u.min(),-.002710)
 else:
  assert (u.idxmax(),u.idxmin())==('SBER','MTLR')
  ck(w['2018-03'],.003750);ck(w['2018-04'],-.003053)
  ck(u['SBER'],.002740);ck(u['MTLR'],-.001497)
  ck(v.best_s,.001787);ck(v.best_v,.001787)
 assert dc[(dc.branch==['full','T2019'][j])&(dc.h==22)&(dc.signal=='I')].wins.item()==[0,2][j]
for src in (D/'freeze615.csv',P/'early_615/ledger.csv'):
 z=load(src)
 t=z[z.block.str.contains('Q')].pivot(index=['branch','block','h'],columns='rule',values='sha256')
 for k in 'MIB':
  for r in ['B','XP','Y','Q','S']+[k+t for t in 'FUC']+(['IR'] if k=='B' else []):
   assert (t[k+'R']!=t[r]).all()
print('PASS')
