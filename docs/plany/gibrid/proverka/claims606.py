from score606 import *
errors=[]
def ck(a,b,k=6):
 print(a,b)
 if not np.isclose(np.round(a,k),b,rtol=0,atol=1.e-14):errors.append((a,b))
l=load(D/'ledger606.csv')
def sel(t):
 a=load(D/(t+'606.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
y=load(D/'decision606.csv')
assert not y.passed.any() and len(y)==18 and y.wins.max()==1
assert y.outer.sum()==1 and tuple(y.loc[y.outer,['branch','h','signal','wins']].iloc[0])==('full',1,'L',0)
m=sel('params')
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['XP','FA','FN','FR','RA','RN','RR','LA','LN','LR']):
  ck(a.loss[r],[[.314174,.313840,.313938,.314041,.313608,.313908,.313883,.313976,.313947,.313885],[.425923,.425937,.426118,.425734,.424781,.425091,.425557,.424365,.424187,.426205]][i][j])
 allh=l[l.block==yr].pivot(index='h',columns='rule',values='loss')
 for k in 'FRL':
  delta=allh[[k+t for t in 'ANCGZE']+['B','XP']].subtract(allh[k+'R'],axis=0)
  print(yr,k,'control losses minus R');print(delta.to_string())
 assert a.loss.FA<a.loss.FN and a.loss.RA<a.loss.RN and a.loss.LN<a.loss.LA<a.loss.XP
 assert a.loss.RA<a.loss.RR<a.loss.XP
 f=(g.XP-g.FR).loc[yr];d=(g.XP-g.RR).loc[yr];v=(g.XP-g.LR).loc[yr]
 assert (f.loc['month']>0).sum()==8
 ck(f.loc['ticker','MTLR'],[.000162,.000225][i])
 ck(a.loss.XP-a.loss.FR,[.000132,.000188][i])
 r=p.loc[yr,'RR']
 if i==0:
  ck(r.logpart,-.000287);ck(r.linear,.000578)
  assert a.mae.RR>a.mae.XP and a.rmse.RR>a.rmse.XP
  assert a.loss.LR<a.loss.XP
 else:
  z=m[(m.block==yr)&(m.x==0)&(m.signal=='F')].pivot(index='ticker',columns='mode',values='phi')
  assert len(z)==17
  ck(abs(z.A).median(),.007343);ck(abs(z.N).median(),.007369);ck(abs(z.A-z.N).median(),.001134)
  assert a.loss.FE<a.loss.FR and a.loss.RG<a.loss.RR
  assert (d.loc['t'][['0','1']]>0).all() and (d.loc['ticker']>0).sum()==7
  for j,code in enumerate(['XP','RR']):
   ck(a.rmse[code]*1e4,[7.9516,7.9508][j],4);ck(a.mae[code]*1e4,[2.6691,2.6672][j],4)
  ck(r.gain,.000366);ck(r.best_s,.000351);ck(r.cost,-.002028)
  assert (r.up,r.false_up)==(1807,1307)
  ck(v.loc['month','2018-03'],-.000571);ck(a.loss.XP-a.loss.LR,-.000282)
  assert (allh.loc[5,['FR','RR','LR']]>allh.XP[5]).all()
assert not errors,errors
print('PASS')
