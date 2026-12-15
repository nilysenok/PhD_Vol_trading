from score628 import *
import hashlib
print(hashlib.sha256((P/'deep_628/ANALIZ.md').read_bytes()).hexdigest())
errors=[]
def ck(x,a,n=6):
 print(x,a)
 if abs(round(float(x),n)-a)>=1e-12:errors.append((x,a))
data=load(D/'ledger628.csv')
w=load(D/'params628.csv')
grp=load(D/'groups628.csv')
ga=load(D/'gains628.csv')
dc=load(D/'decision628.csv')
assert len(dc)==18 and dc.passed.sum()==0 and dc.wins.sum()==0 and dc.outer.sum()==0
assert data.n.sum()==1367640 and len(data)==1080 and (data.days*17).sum()==1540200
for path in [D/'certificates628.csv',P/'early_628/certificates.csv']:
 cert=pd.read_csv(path,dtype=str)
 if 'h' in cert:cert=cert[cert.h=='1']
 cert=cert[cert.block!='2015Q1']
 dim=cert.pivot(index=['branch','block'],columns='rule',values='squared').apply(lambda a:a.map(Q))
 assert len(dim)==16
 for j,t in enumerate('VJD'):
  R=dim[t+'R'];G=dim[t+'G']
  print(t,'R zero',sum(R==0),'G zero',sum(G==0),'R<G',sum(R<G),'R=G',sum(R==G))
  assert sum(R==0)==0 and sum(G==0)==[2,7,0][j]
  if t=='J':assert sum(R<G)==4
  if t=='D':assert (R==G).all()
 ext=cert[(cert.rule=='DR')&(cert.block.isin(['2016','2018']))]
 assert len(ext)==2 and (ext.w0.map(Q)==1).all()
for j,y in enumerate(('2016','2018')):
 a=data[data.block==y].pivot(index='rule',columns='h',values='loss')
 m=data[(data.block==y)&(data.h==22)].set_index('rule')
 names=grp[(grp.block==y)&(grp.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==y)&(ga.h==22)].set_index(['parent','signal'])
 param=w[(w.block==y)&(w.h==22)].set_index('rule')
 for k,t in enumerate('VJD'):
  for i,h in enumerate([1,5,22]):
   ck((a.loc['XP',h]-a.loc[t+'R',h])*1e6,[[[1.719,1.236,407.177],[23.536,.674,471.123],[28.414,-.071,597.599]],[[16.375,12.501,-408.879],[7.385,-7.332,-92.651],[82.433,-4.726,-392.057]]][j][i][k],3)
 assert (a.loc['VM']<a.loc['VR']).all() and (a.loc['JM']>a.loc['JR']).all()
 ck((a.loc['VR',22]-a.loc['VM',22])*1e6,[35.588,42.873][j],3)
 d=names.XP-names.VR;u=d.loc['ticker'];mo=d.loc['month']
 assert (u>0).sum()==[15,12][j] and (mo>0).sum()==[10,7][j] and (d.loc['t'][['0','1']]>0).all()
 g=gains.loc[('XP','VR')]
 if j:
  ck(u['SBER']*1e6,18.641,3);ck(u['AFLT']*1e6,-11.105,3)
  ck(mo['2018-03']*1e6,63.327,3);ck(g.best_v*1e6,34.498,3)
  assert (g.up,g.false_up)==(1853,1314) and a.loc['VC',5]<a.loc['VR',5]
  u=(names.XP-names.JR).loc['ticker']
  assert (u>0).sum()==8 and u.idxmin()=='RTKM' and a.loc['JC',22]<a.loc['JR',22]
 assert param.loc['JR','N']==[148,476][j]
 ck(param.loc['JR','t1'],[-.000700,.004930][j])
 assert param.loc['DR','t1']==0
 h1=w[(w.block==y)&(w.h==1)].set_index('rule')
 for field in ['d','A','t','t0','t1','delta']:
  assert h1.loc['DR',field]==h1.loc['DS',field]
 z=gains.loc[('XP','DR')]
 assert z.up==0
 if j:
  ck(z.logpart*1e6,8644.660,3);ck(z.linear*1e6,-9036.718,3)
  d=names.XP-names.DR;u=d.loc['ticker'];mo=d.loc['month']
  assert (u>0).sum()==9
  ck(d.loc['t']['1']*1e6,6.098,3);ck(d.loc['t']['0']*1e6,-398.155,3)
  ck(u['SBER']*1e6,-201.393,3)
  ck(mo['2018-03']*1e6,-1006.160,3);ck(mo['2018-04']*1e6,363.351,3)
 for i,r in enumerate(['XP','VR','DR']):
  ck(m.loc[r,'rmse']*1e4,[[4.833426,4.833202,4.826733],[7.951576,7.951435,7.949987]][j][i])
  ck(m.loc[r,'mae']*1e4,[[3.026214,3.026039,3.014295],[2.669094,2.668863,2.654043]][j][i])
assert not errors,errors
print('PASS')
