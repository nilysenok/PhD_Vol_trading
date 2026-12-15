from score599 import *
L=load(D/'ledger599.csv')
L=L[L.block.isin(['2016','2018'])].set_index(['block','h','rule'])
def pivot(tag):
 a=load(D/(tag+'599.csv'))
 return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=pivot('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=pivot('gains').set_index(['block','signal'])
d=pivot('diag').set_index(['block','signal'])
m=pivot('params')
S=pivot('support')
assert S.active.sum()==34
assert not load(D/'decision599.csv').passed.any()
loss=L.loss.unstack()
assert (loss.I>loss.O).all() and (loss.I>loss.I0).all() and (loss.O>loss.XP).sum()==5
def check(a,b,k=6):
 print(a,b)
 assert np.isclose(np.round(a,k),b,rtol=0,atol=1e-14)
for i,y in enumerate(('2016','2018')):
 a=loss.loc[(y,22)]
 for j,rule in enumerate(['XP','O','I','I0','G','A','J','AJ']):
  check(a[rule],[[.314174,.316301,.322535,.321734,.321235,.321238,.321213,.321226],[.425923,.433959,.438023,.436773,.437303,.437312,.437335,.437322]][i][j])
 assert (a.J-a.AJ)*(a.A-a.AJ)<0 and a.A>a.G
 assert (a.J<a.J0)==(i==0)
 u=(g.O-g.I).loc[y];v=(g.G-g.J).loc[y]
 assert (v.loc['ticker']>0).sum()==9
 assert v.loc['t','0']<0<v.loc['t','1']
 assert u.loc['t','0']<0
 check(u.loc['ticker','MTLR'],[-.003084,-.002418][i])
 check(a.G-a.J,[.000021,-.000032][i])
 if i==0:assert u.loc['t','1']<0
 else:
  assert (u.loc['month']>0).sum()==9
  check(u.loc['month','2018-03'],-.004975)
  check(a.O-a.I,-.004064)
  check(u.loc['ticker','VTBR'],.000830)
  t=p.loc[(y,'I')]
  assert t.up==1190 and t.false_up==806
  check(t.cost,-.002095)
  for k,key in enumerate(['O','I']):
   r=L.loc[(y,22,key)]
   check(r.rmse*1e4,[7.9572,7.9616][k],4)
   check(r.mae*1e4,[2.6203,2.6066][k],4)
 for j,key in enumerate('AJ'):
  row=d.loc[(y,key)]
  check(row.distance,[[.012425,.016869],[.434495,.357232]][j][i])
  check(row.norm,[[.001185,.001020],[.025938,.014573]][j][i])
 q=m[(m.block==y)&(m.rule=='I')].iloc[0]
 coeff=q[['b'+str(k) for k in range(17)]].to_numpy(float)
 assert abs(q.beta-coeff.mean())<1.e-11
 theta=coeff+q.beta
 assert abs(q.beta**2+(coeff**2).mean()-theta.var()-.5*theta.mean()**2)<1.e-11
 print('β, mean(b)',q.beta,coeff.mean())
print('PASS')
