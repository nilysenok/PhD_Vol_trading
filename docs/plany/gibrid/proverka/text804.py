import pandas as pd
def f(tag):return pd.read_csv(tag+'804.csv',float_precision='round_trip',dtype={'block':str})
a=f('summary');g=f('personal');q=f('pairs')
print(a.to_string(index=False))
u=g[(g.source=='G')&(g.n>=22)]
print('failing',u[u.ok==0].to_string(index=False))
for (block,h,src),v in g[g.block.str.len()==4].groupby(['block','h','source']):
 print(block,h,src,v.n.min(),v.n.max(),v[['H','minus','plus']].mean().to_dict(),v.loc[v.eff_p.idxmin(),'ticker'],v.eff_p.min(),v.loc[v.max_p.idxmax(),'ticker'],v.max_p.max(),v.left_p.min())
for (block,h),v in q[q.block.str.len()==4].groupby(['block','h']):
 print(block,h,'collapse',((v.before>1e-12)&(v.after<=1e-12)).sum(),'rise',((v.after>1e-12)&(v.before<=1e-12)).sum())
