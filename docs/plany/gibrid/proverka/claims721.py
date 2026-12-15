from audit721 import *
import hashlib
print(hashlib.sha256((P/'deep_721/ANALIZ.md').read_bytes()).hexdigest())
for name in ['','common']:
 panel=load(D/f'panel{name}721.csv.gz')
 s=load(D/f'summary{name}721.csv')
 for yr,exp,lo,ma,mn,pr in [('2016',[4284,1241,1157,1157,209,601,580,3704],210,.30456,.003086,18.1),('2018',[4318,1414,1364,1363,264,457,810,3508],199,.09193,.002128,19.4)]:
  a=s[s.block==yr].set_index('ticker');b=panel[panel.block==yr]
  c=b[b.complete==1]
  assert a[['requests','peer','complete','valid','flip','opposite','fragile','activeC']].sum().tolist()==exp
  print(yr,c.change.max(),c.change.mean(),a.activeC.min(),b.H.max())
  assert round(c.change.max(),5)==ma and round(c.change.mean(),6)==mn
  assert round(100*a.flip.sum()/a.valid.sum(),1)==pr
  assert (b.H<0).all() and (b.activeA==1).all() and (b.activeB==1).all() and a.activeC.min()>=lo
  if yr=='2018':
   assert a.loc[['MTLR','PHOR'],['flip','valid']].values.tolist()==[[2,63],[26,77]]
   assert a.loc[['LKOH','OGKB'],'opposite'].tolist()==[3,69]
 q=s[s.branch=='T2019'].groupby('block')[['valid','flip']].sum()
 print(q)
 assert q.loc['2015Q2','valid']==18 and q.loc['2017Q3'].tolist()==[82,20]
 g=load(D/f'gate{name}721.csv');assert g.passed.sum()==g.outer.sum()==6 and g.wins.tolist()==[3,3,3,11,11,11]
 assert load(D/f'gate{name}720.csv').passed.sum()==1
print((.05-np.log1p(.05))/4)
print('PASS')
