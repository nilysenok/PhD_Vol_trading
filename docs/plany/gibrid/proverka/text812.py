import pandas as pd
a=pd.read_csv('detail812.csv')
b=pd.read_csv('detail811.csv')
for y in ('2016','2018'):
 q=a[a.block==y]
 print(y,q.sum(numeric_only=True).to_dict())
 print('old slots',b.loc[b.block==y,'slots'].sum())
q=a[a.block.str.contains('Q') & (a.branch=='T2019')]
for k in 'ALC':
 x=q[['block','ticker','phase','live']+[k+z for z in ('nz','free','plus','minus')]]
 x=x[(x.iloc[:,3:]<[22,22,2,1,1]).any(axis=1)]
 print(k,len(x),x.ticker.value_counts().to_dict(),(x.iloc[:,3:]<[22,22,2,1,1]).sum().to_dict())
 print(x.to_string(index=False))
