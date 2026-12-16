import pandas as pd
a=pd.read_csv('detail807.csv')
for c in ['ap','an','rp','rn','sp','sn','changed','interior']:
 print(c,len(a[a[c]==0]),len(a[(a[c]==0)&(a.live>=22)]))
print(a.groupby(['branch','block'])['days missing flat cold live common interior'.split()].sum())
print(a[a.live<22].iloc[:,:17].to_string(index=False))
print(a[a.block.str.len()==4].iloc[:,:17].to_string(index=False))
