from run771 import *
t=load(D/'moments771.csv');u=t[t.n>0]
print(u.groupby('part')[['minimum','det','v0','v1','dv','dr','di']].agg(['min','max']).to_string())
print(u.groupby('part')[['over0','over1','negative0','negative1','complex0','complex1']].sum())
a=u[(u.part=='new')&u.block.isin(['2016','2018'])]
print(a.groupby(['block','h'])[['total','n','fifteen','few','over0','over1']].sum())
print(a.groupby(['block','h'])[['v0','v1','q0','l0','q1','l1','dv','dr','di','dropv','dropr','dropi']].mean().to_string())
for (b,h),z in a.groupby(['block','h']):
 print(b,h,z.minimum.min(),z.det.min(),z.n.min(),z.n.max())
 for k in ['v','r','i']:
  delta=z['d'+k]
  print(k,delta.abs().mean(),delta.min(),delta.max(),(delta>0).sum(),(delta.abs()>z['drop'+k]).sum(),z.loc[delta.abs().idxmax(),'ticker'])
