from run762 import *
a=load(D/'annual762.csv')
s=load(D/'support762.csv')
a=a[a.branch=='T2019']
for y,z in a.groupby('year'):
 q=z.sum(numeric_only=True)
 print(y,q[['days','local','common','nx','nv','nc_active','n','z','n2','n3','n4','few','flat','nc']].to_dict())
 print('abs avg',(q[['ax','av','ac','e2','e3','e4','ec']]/(S*q.days)).to_dict())
 for k in ['common','nx','nv','nc_active']:
  c=z.set_index('ticker')[k];print(k,c.idxmin(),c.min(),c.idxmax(),c.max())
print(a.groupby('ticker')[['days','local','common','nx','nv','nc_active']].sum())
print(a.sum(numeric_only=True))
print(s[s.active==1].groupby(['signal','h'])[['old_days','old_min','new_days','new_min','personal']].min())
