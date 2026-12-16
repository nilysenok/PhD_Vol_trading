import pandas as pd
def f(tag):return pd.read_csv(tag+'810.csv',float_precision='round_trip')
r=f('ray');j=f('joint');p=f('personal')
eps=1.e-12
r['excess']=(r.d0>eps)&(r.d1< -eps)
r['fragile']=(r.d0>eps)&(r.dv< -eps)
r['change']=abs(r.ds-r.dv)
r['zero']=(r.d0< -eps)
for tab in [r,j]:
 print(tab.to_string(index=False,float_format='%.11f'))
print(r.groupby(['base','block'])[['excess','fragile','zero']].sum())
print(p.assign(p=p.d0>eps,w=p.dv>eps).groupby(['base','block','rule','h'])[['p','w']].sum())
print(r.loc[r.change.idxmax()])
print('changes',sum(r.change>eps))
print('minabs',abs(j.delta).min(),abs(r.d0).min(),abs(r.d1).min(),abs(r.dv).min())
