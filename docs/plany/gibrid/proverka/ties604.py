from base604 import *
for table in (D/'freeze604.csv',A/'ledger.csv'):
 d=load(table);d=d[d.block.str.contains('Q')]
 print(table.name)
 for (br,h),g in d.groupby(['branch','h']):
  hashes=g.pivot(index='block',columns='rule',values='sha256')
  for key in 'SGI':
   r=hashes[key+'R']
   diff=hashes[['B','XP',*[key+k for k in 'HVTQOE']]].ne(r,axis=0)
   print(br,h,key,'distinct H,V',diff[key+'H'].sum(),diff[key+'V'].sum(),'vs all',diff.all(axis=1).sum())
