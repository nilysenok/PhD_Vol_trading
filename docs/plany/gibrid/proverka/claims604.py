from score604 import *
errors=[]
def ck(a,b,k=6):
 print(a,b)
 if not np.isclose(np.round(a,k),b,rtol=0,atol=1.e-14):errors.append((a,b))
l=load(D/'ledger604.csv')
def sel(t):
 a=load(D/(t+'604.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
y=load(D/'decision604.csv').set_index(['branch','h','signal'])
assert not y.passed.any() and len(y)==18
m=sel('params')
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['XP','SR','SH','SV','GR','GH','GV','IR','IH','IV']):
  ck(a.loss[r],[[.314174,.315686,.321096,.317441,.314213,.313806,.313978,.314150,.314043,.313918],[.425923,.427786,.430797,.429317,.425585,.425669,.425730,.426056,.425920,.426310]][i][j])
 allh=l[l.block==yr].pivot(index='h',columns='rule',values='loss')
 for k in 'SGI':
  delta=allh[[k+t for t in 'HVTOQE']+['XP']].subtract(allh[k+'R'],axis=0)
  print(yr,k,'control losses minus R');print(delta.to_string())
 assert (allh.SR<allh.SH).all()
 assert a.loss.SR<min(a.loss.SV,a.loss.ST) and a.loss.SR>max(a.loss.XP,a.loss.SO)
 s=(g.XP-g.SR).loc[yr];d=(g.XP-g.GR).loc[yr];v=(g.XP-g.IR).loc[yr]
 assert v.loc['t','0']>0 and v.loc['t','1']<0
 ck(p.loc[yr,'IR'].gain,[.000023,-.000133][i])
 for j,ch in enumerate('SGI'):ck(m[(m.block==yr)&(m['mode']=='R')&(m.signal==ch)].hits.median(),[[11,11,12],[12,13,17]][i][j])
 if i==0:
  ck(s.loc['t','0'],.000706);ck(s.loc['t','1'],-.002217)
  assert (allh.SE.loc[[1,5]]<allh.SR.loc[[1,5]]).all() and (allh.SR.loc[[1,5]]<allh.XP.loc[[1,5]]).all()
  assert a.loss.GR>max(a.loss.XP,a.loss.GH,a.loss.GV)
  ck(p.loc[yr,'IR'].best_s,.000153)
 else:
  assert (s.loc['t'][['0','1']]<0).all()
  r=p.loc[yr,'SR'];assert (r.up,r.false_up)==(1099,809)
  ck(r.cost,-.003400);ck(r.gain,-.001863)
  assert (d.loc['ticker']>0).sum()==12 and (d.loc['month']>0).sum()==2
  ck(p.loc[yr,'GR'].gain,.000338);ck(d.loc['month','2018-03'],.001364);ck(p.loc[yr,'GR'].best_s,.000879)
  for j,code in enumerate(['XP','GR']):
   ck(a.rmse[code]*1e4,[7.9516,7.9510][j],4);ck(a.mae[code]*1e4,[2.6691,2.6707][j],4)
  ck(a.loss.GQ,.425369);assert a.loss.GQ<a.loss.GR
  ck(a.mae.IR*1e4,2.6683,4);ck(v.loc['ticker','SBER'],-.000538)
  assert y.loc[('T2019',1,'I'),'names']==12 and allh.IT[1]<allh.IR[1]
  assert y.loc[('T2019',5,'G'),'wins']==y.loc[('T2019',22,'G'),'wins']==2
assert not errors,errors
print('PASS')
