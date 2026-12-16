import pandas as pd
a=pd.read_csv('detail814.csv')
for k,x,nz in [('X','X','live'),('R','Xstable','live'),('T','D','validT')]:
 p,m=(['XstableP','XstableM'] if k=='R' else [x+'plus',x+'minus'])
 a[k]=(a[nz]>=22)&(a[p]>0)&(a[m]>0)
 if k=='X':a[k]&=a.Xfree>=2
 q=a[~a[k]]
 print(k,len(q),(q[nz]<22).sum(),q.ticker.value_counts().to_dict())
print(a.groupby(['branch','block']).agg({k:'sum' for k in ['days','cold','short','live','old','X','R','T']}).to_string())
print('all',a.sum(numeric_only=True).to_dict())
for y in ['2016','2018']:
 v=a[a.block==y]
 print(y,v.sum(numeric_only=True).to_dict())
 print(v[~v[['X','R','T']].all(axis=1)].to_string(index=False))
 for k in 'XLD':
  print(k, 'flip and lost',int(sum(v[k+s].sum()*t for s,t in [('stableP',1),('stableM',1),('plus',-1),('minus',-1),('flip',1),('lost',1)])))
