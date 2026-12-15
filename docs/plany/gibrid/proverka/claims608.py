from score608 import *
import re
txt=(P/'deep_608/ANALIZ.md').read_text()
print(hashlib.sha256(txt.encode()).hexdigest())
data=load(D/'ledger608.csv')
inputs=load(D/'inputs608.csv.gz')
tables=load(D/'params608.csv')
g=load(D/'groups608.csv')
d=load(D/'decision608.csv')
assert len(data)==1242 and len(d)==18 and not d.passed.any() and not d.outer.any()
for source in (D/'freeze608.csv',P/'early_608/ledger.csv'):
 z=load(source).pivot(index=['branch','block','h'],columns='rule',values='sha256')
 assert (z.DR==z.TZ).all()
 for k in 'DAT':
  for r in ['XP','B']+[k+t for t in 'MEIOJZ']:
   assert (z[k+'R']!=z[r]).all()
cases=re.findall(r'^([A-Z]{2})\s+(0,\d{6})\s+(0,\d{6})$',txt,re.M)
assert len(cases)==10
for i,yr in enumerate(('2016','2018')):
 a=data[data.block==yr].pivot(index='rule',columns='h',values='loss')
 metrics=data[(data.block==yr)&(data.h==22)].set_index('rule')
 names=g[(g.block==yr)&(g.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 gains=load(D/'gains608.csv')
 ar=gains[(gains.block==yr)&(gains.h==22)&(gains.signal=='A')].iloc[0]
 for row in cases:
  print(yr,row[0],a.loc[row[0],22])
  assert f"{a.loc[row[0],22]:.6f}"==row[i+1].replace(',','.')
 assert inputs.loc[inputs.block==yr,'ready'].sum()==(2550,2397)[i]
 n=tables.loc[(tables.block==yr)&(tables.h==22),'n']
 assert (n.min(),n.max())==[(122,135),(304,317)][i]
 print(a.subtract(a.loc['XP'],axis=1).to_string())
 assert (a.loc[['DR','AR','TR'],5]>a.loc['XP',5]).all()
 assert (a.loc['DR',22]>a.loc['DM',22])==(i==0)
 assert (a.loc['DR',22]>a.loc['DJ',22])==(i==0)
 assert ar.linear>0 and ar.logpart< -ar.linear
 dr=names.XP-names.DR;arv=names.XP-names.AR
 print(dr.loc['t'],arv.loc['t'])
 assert (arv.loc['t'][['0','1']]<0).all()
 if i==0:
  assert (ar.up,ar.false_up)==(1381,1090)
  assert round(ar.cost,6)==-.007960
  assert a.loc['XP',1]>a.loc['DR',1]>=a.loc['DZ',1]
  assert round(a.loc['TZ',22],6)==round(a.loc['TR',22],6)
 else:
  assert round(a.loc['DR',22]-a.loc['XP',22],6)==.002936
  assert round(dr.loc['month','2018-03'],6)==-.002253
  assert (dr.loc['ticker']>0).sum()==6 and (dr.loc['t'][['0','1']]<0).all()
  for j,r in enumerate(['XP','DR']):
   assert round(metrics.loc[r,'rmse']*1e4,4)==[7.9516,7.9585][j]
   assert round(metrics.loc[r,'mae']*1e4,4)==[2.6691,2.6703][j]
  assert (arv.loc['ticker']>0).sum()==4 and (arv.loc['month']>0).sum()==3
  assert a.loc['AM',22]<a.loc['AR',22]<a.loc['AJ',22]
  assert a.loc['TR',22]<a.loc['TZ',22]
print('PASS')
