from score605 import *
errors=[]
def ck(a,b,k=6):
 print(a,b)
 if not np.isclose(np.round(a,k),b,rtol=0,atol=1.e-14):errors.append((a,b))
l=load(D/'ledger605.csv')
def sel(t):
 a=load(D/(t+'605.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
y=load(D/'decision605.csv')
assert not y.passed.any() and len(y)==18 and (y.wins<np.where(y.branch=='full',3,9)).all()
y=y.set_index(['branch','h','signal'])
m=load(D/'params605.csv');peak=abs(m.full-m.direct).max()
print('direct check',peak)
assert peak<1e-12
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['XP','FA','FT','FE','RA','RT','RE','LA','LT','LE']):
  ck(a.loss[r],[[.314174,.313840,.317523,.313915,.313608,.313939,.313492,.313976,.315634,.313458],[.425923,.425937,.427382,.425949,.424781,.425803,.424824,.424365,.424503,.424318]][i][j])
 allh=l[l.block==yr].pivot(index='h',columns='rule',values='loss')
 for k in 'FRL':
  delta=allh[[k+t for t in 'OTUE']+['B','XP']].subtract(allh[k+'A'],axis=0)
  print(yr,k,'control losses minus A');print(delta.to_string())
  assert delta.loc[22,k+'T']>0
 assert (allh.FA<allh.FT).all()
 assert a.loss.LE<a.loss.LA<a.loss.XP and a.loss.RA<a.loss.XP
 assert allh.RA[5]>allh.XP[5]
 z=m[(m.block==yr)&(m.x==0)&(m.signal=='F')]
 assert (z.r-z.l>0).all() and len(z)==51
 for j,h in enumerate((1,22)):
  r=z[z.h==h]
  ck((r.r-r.l).median(),[[.286324,.198529],[.270110,.157538]][i][j])
 f=(g.XP-g.FA).loc[yr];d=(g.XP-g.RA).loc[yr];v=(g.XP-g.LA).loc[yr]
 if i==0:
  ck(p.loc[yr,'FA'].gain,.000334);ck(f.loc['ticker','MTLR'],.000372)
  assert tuple(y.loc[('full',22,'F'),['names','wins']])==(8,0)
  assert a.loss.RE<a.loss.RA
  ck(v.loc['t','0'],.001012);ck(v.loc['t','1'],-.000814)
 else:
  assert (allh.FA>allh.XP).all()
  assert tuple(y.loc[('T2019',22,'R'),['names','wins','outer']])==(8,2,True)
  assert (d.loc['t'][['0','1']]>0).all()
  r=p.loc[yr,'RA']
  ck(r.gain,.001142);ck(r.linear,.000612);ck(r.logpart,.000530)
  ck(r.best_s,.000453);ck(d.loc['ticker','MTLR'],.001465)
  for j,code in enumerate(['XP','RA','LA']):
   ck(a.rmse[code]*1e4,[7.9516,7.9505,7.9488][j],4);ck(a.mae[code]*1e4,[2.6691,2.6656,2.6729][j],4)
  t=p.loc[yr,'LA'];ck(t.gain,.001557);ck(t.best_s,.002005);ck(t.cost,-.004113)
  assert (v.loc['month']>0).sum()==5 and (v.loc['ticker']>0).sum()==5
  assert (t.up,t.false_up)==(1659,1182)
assert not errors,errors
print('PASS')
