from audit721 import *
import numpy as np
for label in ['','common']:
 def get(tag):return load(D/(tag+label+'721.csv'+('.gz' if tag=='panel' else '')))
 panel=get('panel');s=get('summary');t=get('stats');g=get('gate')
 assert g.passed.sum()==6 and g.wins.tolist()==[3,3,3,11,11,11] and g.outer.sum()==6
 threshold=1.e-10
 for name in ['A','B','B0','C','H','R','III','low','high']:
  values=panel[name].abs()
  print(name,'nearest',abs(values-threshold).min(),values[values>threshold].min())
 for yr in ['2016','2018']:
  a=s[s.block==yr].set_index('ticker');b=panel[panel.block==yr]
  print(yr,a.iloc[:,3:17].sum().to_dict())
  print(a[['III','flip','valid','opposite','fragile','average','maximum']].to_string())
  print('centres',((b.B.abs()>threshold)&(b.B0.abs()>threshold)).sum())
  print('change',b[b.complete==1].change.mean(),b[b.complete==1].change.max(),b[b.complete==1].change.idxmax())
  print('flip',b.flip.sum()/a.valid.sum(),'fragile',a.fragile.sum()/a.R.sum())
  print('abs',b[['A','B','C','H','R']].abs().mean().to_dict())
  for i,j in [('A','U'),('A','H'),('B','B0'),('C','R')]:
   print(i,j,(b[i]*b[j]).mean()/np.sqrt((b[i]**2).mean()*(b[j]**2).mean()))
print('PASS')
