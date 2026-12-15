from score607 import *
errors=[]
def ck(a,b,k=6):
 print(a,b)
 if not np.isclose(np.round(a,k),b,rtol=0,atol=1e-14):errors.append((a,b))
l=load(D/'ledger607.csv')
def sel(t):
 a=load(D/(t+'607.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
y=load(D/'decision607.csv')
assert not y.passed.any() and len(y)==18
y=y.set_index(['branch','h','signal'])
peers=load(D/'dates607.csv.gz')
assert peers.peers.value_counts().to_dict()=={16:44744,15:4160,0:2}
assert load(D/'params607.csv').ready.all()
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['XP','IR','IA','IC','MR','MA','MC','BR','BA','BC']):
  ck(a.loss[r],[[.314174,.313512,.313796,.314205,.314210,.314217,.314140,.313920,.313976,.313501],[.425923,.426749,.425678,.425218,.425819,.425915,.426137,.426311,.424365,.425007]][i][j])
 allh=l[l.block==yr].pivot(index='h',columns='rule',values='loss')
 for k in 'IMB':
  delta=allh[[k+t for t in 'APQCDZE']+['B','XP']].subtract(allh[k+'R'],axis=0)
  print(yr,k,'control losses minus R');print(delta.to_string())
 assert tuple(y.loc[(('full','T2019')[i],5,'I'),['outer','wins','names']])==(True,0,10)
 v=(g.XP-g.IR).loc[yr];m=(g.XP-g.MR).loc[yr];b=(g.XP-g.BR).loc[yr]
 if i==0:
  assert (allh.MR>allh.XP).all()
  ck(a.loss.XP-a.loss.IR,.000662);ck(v.loc['t','0'],.000995);ck(v.loc['t','1'],-.000333)
  assert a.mae.IR<a.mae.XP and a.rmse.IR<a.rmse.XP
  assert tuple(y.loc[('full',1,'B'),['outer','wins']])==(True,0)
 else:
  assert (allh.MR<allh.XP).all()
  assert (v.loc['t'][['0','1']]<0).all() and a.loss.IC<a.loss.IR
  assert (m.loc['ticker']>0).sum()==13 and (m.loc['month']>0).sum()==7 and (m.loc['t'][['0','1']]>0).all()
  ck(m.loc['month','2018-03'],.000107);ck(a.loss.XP-a.loss.MR,.000103)
  for j,code in enumerate(['XP','MR']):
   ck(a.rmse[code]*1e4,[7.9516,7.9514][j],4);ck(a.mae[code]*1e4,[2.6691,2.6690][j],4)
  r=p.loc[yr,'MR'];ck(r.cost,-.000198)
  assert (r.up,r.false_up)==(2845,2017)
  assert a.loss.ME<a.loss.MR and y.loc[('T2019',22,'M'),'wins']==2
  assert a.loss.BR>max(a.loss.BA,a.loss.BC,a.loss.XP)
  assert (b.loc['month']>0).sum()==8 and (b.loc['t'][['0','1']]<0).all()
  ck(b.loc['month','2018-03'],-.000659);ck(a.loss.XP-a.loss.BR,-.000388)
  assert p.loc[yr,'BR'].linear<0 and p.loc[yr,'BR'].logpart<0
assert not errors,errors
print('PASS')
