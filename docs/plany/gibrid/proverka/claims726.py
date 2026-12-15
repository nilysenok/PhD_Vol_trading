from run726 import *
frozen('FREEZE726.txt')
m=load(D/'summary726.csv')
o=m[m.ticker=='ALL'].copy()
f=m[m.ticker!='ALL'].copy()
g=load(D/'groups726.csv')
t=load(D/'theory726.csv').set_index('law')
epsilon=1e-10
for df in (o,f,g):
 a=df[['d0','d1','d2','d3']]
 df['change']=(a.max(1)>epsilon)&(a.min(1)<-epsilon)
 for k in 'ABH':
  r=abs(t.at['P',k]-t.at['N',k]) if k!='H' else abs(t.at['M',k]-t.at['L',k])
  df[k+'pos']=df[k]>epsilon
  if df is not g:
   df[k+'spread']=df[k+'max']-df[k+'min']
   df[k+'wide']=df[k+'spread']>r
   df[k+'cross']=(df[k+'min']< -epsilon)&(df[k+'max']>epsilon)
for k in 'ABH':print('span',k,abs(t.at['P',k]-t.at['N',k]) if k!='H' else abs(t.at['M',k]-t.at['L',k]))
for q in o,f:
 print(q.groupby(['branch','h'])[['change','Across','Bcross','Awide','Bwide','Hwide']].sum())
 print(q[['change','Across','Bcross','Awide','Bwide','Hwide']].sum())
for q in (o,f):
 a=q[~q.block.str.contains('Q')]
 if q is o:print(a.to_string(index=False,float_format=lambda x:f'{x:.9f}'))
 else:print(a.groupby(['block','h'])[['change','Apos','Bpos','Across','Bcross','Awide','Bwide','Hwide']].sum())
print(g[g.n<=1].groupby(['axis','block','h']).size())
for axis in ('month','t'):
 q=g[(g.n>=2)&(g.axis==axis)]
 print(axis,q.groupby(['block','h']+(['key'] if axis=='t' else [])).agg(dict(n='size',change='sum',Apos='sum',Bpos='sum')))
print('PASS')
