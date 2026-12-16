import pandas as pd
a=pd.read_csv('detail808.csv');b=pd.read_csv('detail807.csv')
for c in ['ap','an','rp','rn','sp','sn','changed','interior']:
 print(c,len(a[a[c]==0]),len(a[(a[c]==0)&(a.live>=22)]))
print(a.groupby(['branch','block'])['days missing flat cold live common interior triple tail diffA diffR changed Z YS'.split()].sum().to_string())
print(a[(a.live<22)|(a.common<22)|(a.triple<22)].iloc[:,:21].to_string(index=False))
print(a[a.block.str.len()==4].iloc[:,:21].to_string(index=False))
print('decrease',sum(a.live<b.live),sum(a.common<b.common))
print('minima',a['live common interior ap an rp rn sp sn changed triple tail diffA diffR'.split()].min())
