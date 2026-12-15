from score602 import *
def check(a,b,k=6):
 print(a,b)
 assert np.isclose(np.round(a,k),b,rtol=0,atol=1.e-14)
l=load(D/'ledger602.csv')
def sel(t):
 a=load(D/(t+'602.csv'));return a[a.block.isin(['2016','2018'])&(a.h==22)]
g=sel('groups').pivot(index=['block','axis','key'],columns='rule',values='dq')
p=sel('gains').set_index(['block','signal'])
c=sel('counts').groupby(['block','signal','ref'])[['changed','active','missing','table','group','outside']].sum()
y=load(D/'decision602.csv')
assert not y.passed.any() and y.wins.max()==3 and y.outer.sum()==1
w=y[y.wins==3].iloc[0]
assert (w.signal,w.branch,w.h)==('M','T2019',1) and w.namesX==0
r=y[y.outer].iloc[0]
assert (r.signal,r.branch,r.h,r.wins)==('M','full',22,0)
for i,yr in enumerate(('2016','2018')):
 a=l[(l.block==yr)&(l.h==22)].set_index('rule')
 for j,r in enumerate(['B','MBR','JBR','WBR','XP','MXR','JXR','WXR']):
  check(a.loss[r],[[.333242,.332359,.334082,.336517,.314174,.313462,.314616,.314838],[.501598,.502124,.504130,.497267,.425923,.427686,.427135,.423724]][i][j])
 for label in 'MJW':
  for ref in 'BX':
   expected=4284 if i==0 else (4318 if ref=='B' else 4163)
   out=155 if i and ref=='X' else 0
   assert c.loc[yr,label,ref].tolist()==[expected,expected,0,0,0,out]
 assert a.loss.JBR>a.loss.B and a.loss.JXR>a.loss.XP and a.loss.JXD>a.loss.JXR
 check(a.loss.JXD,[.434231,.465260][i])
 m=(g.XP-g.MXR).loc[yr];v=(g.XP-g.WXR).loc[yr]
 if i==0:
  assert a.loss.JBE<a.loss.JBR and a.loss.JXE<a.loss.JXR and a.loss.WBR>a.loss.B and a.loss.WXR>a.loss.XP
  r=p.loc[yr,'MX']
  check(r.gain,.000712);check(r.logpart,.003381);assert r.linear<0
  check(m.loc['month','2016-07'],.001058);check(m.loc['t','0'],.002751);check(m.loc['t','1'],-.002039)
  for j,key in enumerate(['XP','MXR']):
   check(a.rmse[key]*1e4,[4.8334,4.8375][j],4);check(a.mae[key]*1e4,[3.0262,3.0275][j],4)
 else:
  assert m.loc['t','0']<0 and m.loc['t','1']<0
  r=p.loc[yr,'JX']
  assert (r.up,r.false_up)==(1815,1289)
  check(r.cost,-.004289)
  r=p.loc[yr,'WX']
  check(r.gain,.002199);check(r.best_s,.002917);check(v.loc['month','2018-03'],.003304)
  assert (v.loc['month']>0).sum()==5 and (v.loc['ticker']>0).sum()==9
  for j,key in enumerate(['XP','WXR']):
   check(a.rmse[key]*1e4,[7.9516,7.9455][j],4);check(a.mae[key]*1e4,[2.6691,2.6788][j],4)
  q=l[l.block==yr].pivot(index='h',columns='rule',values='loss')
  assert q.WXR[1]>q.XP[1] and q.WXR[5]<q.XP[5]
  e=sel('effects').set_index(['block','signal']).loc[yr,'W']
  check(e.fixed,-.002736);check(e.reaction,.000603)
print('PASS')
