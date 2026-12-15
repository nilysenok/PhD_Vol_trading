from audit720 import *
from math import log1p
print(hashlib.sha256((P/'deep_720/ANALIZ.md').read_bytes()).hexdigest())
for label in ['','common']:
 def get(tag):return load(D/(tag+label+'720.csv'+('.gz' if tag=='panel' else '')))
 panel=get('panel');s=get('summary');t=get('stats');g=get('gate')
 assert g.passed.sum()==1 and g[g.passed==1].signal.item()=='III' and g[g.passed==1].branch.item()=='T2019'
 assert g[g.signal=='III'].wins.tolist()==[2,9]
 assert g[g.signal!='III'].wins.sum()==0 and g[g.signal!='III'].outer.tolist()==[0,0,1,1]
 k=t[(t.signal=='III')&(t.branch=='T2019')].set_index('block')
 print(k[['origins','minimum','today','live','active']].to_string())
 assert k[k.active==0].index.tolist()==['2015Q1','2015Q2','2017Q3']
 assert k.loc['2015Q2'].minimum>=2 and k.loc['2015Q2'].live==0
 for yr,stats,imax,peer,ef,peak,cap,personal,donor in [('2016',[4284,42,71,54,17,1241],.009708,1241,4.32,.4945,2,60,1230),('2018',[4318,55,103,83,20,1413],.011365,1414,4.31,.4951,3,92,1396)]:
  a=s[s.block==yr].set_index('ticker');b=panel[(panel.block==yr)&(panel.peer==1)]
  values=a[['requests','I','II','pos','neg','III']].sum().tolist()
  print(yr,values,a.I_max.max(),len(b),b.effective.mean(),b.largest.mean(),b.capped.sum(),a.personal.sum(),a.donor.sum())
  assert values==stats and round(a.I_max.max(),6)==imax and len(b)==peer and round(b.effective.mean(),2)==ef and round(b.largest.mean(),4)==peak
  assert b.capped.sum()==cap and a.personal.sum()==personal and a.donor.sum()==donor
  assert a.I.MTLR==7
  if yr=='2016':assert a.I.NVTK==a.I.SBER==a.II.SBER==0 and a.II.MTLR==11 and a.III.RTKM==52
  else:assert a.II.min()==3 and a.III.MTLR==66
print((.05-log1p(.05))/3,(log1p(.05)-.05/1.05)/3)
print('PASS')
