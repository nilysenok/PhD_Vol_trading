from score601 import *
l=load(D/'ledger601.csv')
def sel(t):
 a=load(D/(t+'601.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
s=sel('support').set_index('block')
m=load(D/'support601.csv')
y=load(D/'decision601.csv')
assert not y.passed.any() and y.wins.sum()==1
w=y[y.wins==1].iloc[0]
assert (w.signal,w.branch,w.h)==('D','T2019',1)
z=load(D/'freeze601.csv');z=z[z.block.str.contains('Q')].pivot(index=['branch','h','block'],columns='rule',values='sha256')
for branch,truth in [('full',[[1,3,0],[1,3,0],[1,3,2]]),('T2019',[[3,11,5],[4,11,3],[2,11,7]])]:
 a=z.loc[branch]
 for i,h in enumerate(H):
  delta=[(a.loc[h,k]!=a.loc[h,r]).sum() for k,r in zip('RDS','FRH')]
  print(branch,h,delta);assert truth[i]==delta
assert (m[m.block=='2016'].lam==0).all()
def check(a,b,k=6):
 print(a,b)
 assert np.isclose(np.round(a,k),b,rtol=0,atol=1e-14)
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['XP','F','R','D','H','S']):
  check(a.loss[r],[[.314174,.308366,.308366,.317226,.309590,.309590],[.425923,.427758,.439490,.449206,.439729,.443250]][i][j])
 assert (g.R-g.D).loc[(yr,'t')][['0','1']].max()<0
 check(a.loss.R-a.loss.D,[-.008860,-.009716][i])
 assert a.loss.DM<a.loss.D
 if i==0:
  assert ((g.XP-g.R).loc[(yr,'ticker')]>0).sum()==15
  assert s.slam[yr]==0
 else:
  check(s.lam[yr],.597592);check(s.slam[yr],.541332)
  assert (s.n0[yr],s.n1[yr])==(43,42)
  v=(g.F-g.R).loc[yr]
  check(a.loss.R-a.loss.F,.011732)
  assert (v.loc['month']>0).sum()==7 and (v.loc['ticker']>0).sum()==5
  for k,key,c in [('month','2018-03',-.010986),('ticker','SBER',.001903),('ticker','MTLR',-.005577),('t','1',.003029),('t','0',-.014761)]:check(v.loc[k,key],c)
  r=p.loc[yr,'R']
  assert (r.up,r.false_up)==(1624,1132)
  check(r.cost,-.019852)
  for j,key in enumerate('FR'):
   check(a.rmse[key]*1e4,[7.9487,7.9748][j],4)
   check(a.mae[key]*1e4,[2.6284,2.6180][j],4)
  assert ((g.H-g.S).loc[(yr,'ticker')]>0).sum()==4
  check(a.loss.S-a.loss.H,.003521)
  assert a.loss.S<a.loss.S0 and a.mae.S>a.mae.H and a.rmse.S>a.rmse.H
print('PASS')
