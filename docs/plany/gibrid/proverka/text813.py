import pandas as pd
a=pd.read_csv('detail813.csv')
for k in 'XLTF':
 free=a[k+'free'];plus=a[k+'plus'];minus=a[k+'minus']
 assert (free==plus+minus+a[k+'zero']).all()
 a[k]=(a.live>=22)&(free>=2)&(plus>0)&(minus>0)
 q=a[~a[k]]
 print(k,len(q),(q.live<22).sum(),((q.live>=22)&(q[k+'free']<2)).sum(),((q.live>=22)&(q[k+'free']>=2)).sum(),q.ticker.value_counts().to_dict())
print(a.groupby(['branch','block']).agg({k:'sum' for k in ['days','cold','short','live','X','L','T','F']}).to_string())
for y in ['2016','2018']:
 v=a[a.block==y]
 print(y,v.sum(numeric_only=True).to_dict())
 print(v[~v[['X','L','T']].all(axis=1)].to_string(index=False))
