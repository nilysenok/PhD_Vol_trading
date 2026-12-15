from core609 import *
import pandas as pd
from pathlib import Path
import re
def load(file):
 return pd.read_csv(file,keep_default_na=False,float_precision='round_trip',dtype={'block':str,'key':str})
txt=Path('../deep_609/ANALIZ.md').read_text()
print(hashlib.sha256(txt.encode()).hexdigest())
d=load('decision609.csv')
assert len(d)==18 and not d.passed.any() and not d.outer.any() and not d[d.h==22].wins.any()
f=load('freeze609.csv')
st=f.pivot(index=['branch','block','h'],columns='rule',values='sha256')
l=load('ledger609.csv')
p=load('params609.csv')
g=load('groups609.csv')
ga=load('gains609.csv')
for code in 'NSJ':
 for other in ['B','XP']+[code+c for c in 'AFPCUE']:
  dist=st[code+'R']!=st[other]
  print(code,other,'distinct quarters',dist[dist.index.get_level_values('block').str.contains('Q')].groupby(level=['branch','h']).sum().to_list())
for i,yr in enumerate(('2016','2018')):
 a=l[l.block==yr].pivot(index='rule',columns='h',values='loss')
 metrics=l[(l.block==yr)&(l.h==22)].set_index('rule')
 names=g[(g.block==yr)&(g.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=ga[(ga.block==yr)&(ga.h==22)].set_index('signal')
 print(yr);print(a.to_string());print(gains.to_string())
 for sig in 'NSJ':
  r=sig+'R'
  v=names.XP-names[r]
  print(r,(v.loc['ticker']>0).sum(),(v.loc['month']>0).sum(),v.loc['t'].to_dict(),v.loc['month'].to_dict())
 def eq(a,b,k=6):
  print('test',a,b,k)
  assert abs(round(float(a),k)-b)<1e-12
 eq(a.loc['XP',22],[.314174,.425923][i])
 for j,r in enumerate(['NR','SR','JR']):
  eq(a.loc[r,22],[[.314194,.314204,.314034],[.425904,.425874,.425970]][i][j])
  for k,key in enumerate(['XP',r[0]+'A',r[0]+'C']):
   eq(1e6*(a.loc[key,22]-a.loc[r,22]),[[[-20.236,-.020,17.858],[-29.802,-.032,-35.656],[139.632,.454,132.425]],[[18.654,-.025,14.784],[49.065,-.205,-65.391],[-47.109,.001,-73.401]]][i][j][k],3)
  assert a.loc[r,1]>a.loc['XP',1]
  assert (a.loc[r,5]<a.loc['XP',5])==(i==0 and r=='SR')
  t=st.loc[('full' if i==0 else 'T2019')].xs(22,level='h')
  t=t[t.index.str.contains('Q')]
  assert (t.B!=t[r]).all()
  assert (t[['B','XP']+[r[0]+s for s in 'AFPCUE']].ne(t[r],axis=0).all(axis=1)).sum()==(3,11)[i]
  prm=p[(p.block==yr)&(p.h==22)&(p.rule==r)].iloc[0]
  assert (prm.n,prm.dates,prm['rank'])==[(1777,105,3),(4871,287,3)][i]
  if j==2:eq(prm.b2,[-.001779,.000019][i])
 for r,rmse,mae in [[('XP',4.833426,3.026214),('JR',4.834672,3.029492)],[('XP',7.951576,2.669094),('JR',7.951700,2.667798),('SR',7.951742,2.671002)]][i]:
  eq(metrics.loc[r,'rmse']*1e4,rmse);eq(metrics.loc[r,'mae']*1e4,mae)
 v=names.XP-names.JR
 eq(v.loc['t','0'],[.000188,.000539][i]);eq(v.loc['t','1'],[-.000048,-.000586][i])
 m=names.XP-names.SR
 if i==0:
  eq(1e6*(a.loc['XP',5]-a.loc['SR',5]),.166,3);assert a.loc['SA',5]<a.loc['SR',5]
  jr=gains.loc['J'];assert (jr.up,jr.false_up)==(1198,882)
  eq(jr.cost,-.002006);eq(jr.pos,.002703);eq(jr.neg,-.002564)
  eq(jr.best_v,.000086);eq(jr.best_s,.000086)
  eq(v.loc['month','2016-10'],.000194);assert (v.loc['month']>0).sum()==4
  b=v.loc['ticker'];assert (b>0).sum()==10 and (b.idxmax(),b.idxmin())==('LSRG','PHOR')
  eq(max(b),.000333);eq(min(b),-.000358);assert m.loc['ticker','MTLR']<0
 else:
  for code,k in [('N',23),('S',124)]:
   eq(1e6*gains.loc[code,'best_v'],k,0);eq(1e6*gains.loc[code,'best_s'],k,0)
   assert gains.loc[code,'best_s']>gains.loc[code,'gain']
  assert (m.loc['ticker']>0).sum()==8 and ((names.XP-names.NR).loc['ticker']>0).sum()==12
  eq(m.loc['ticker','MTLR']*1e6,129,0)
  eq(gains.loc['S','linear'],.000845);eq(gains.loc['S','logpart'],-.000796)
print('PASS')
