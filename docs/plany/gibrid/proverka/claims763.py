from run763 import *
a=load(D/'annual763.csv')
s=load(D/'support763.csv')
g=load(D/'geometry763.csv')
a=a[a.branch=='T2019']
for k in ['ticker','year']:
 print(a.groupby(k)[['days','local','common','nd','mass','ar']].sum())
print(a.sum(numeric_only=True))
print(s[s.active==1].groupby(['signal','h'])[['old_days','old_min','new_days','new_min','personal']].min())
print(g.groupby(['signal','strong','rank','without']).size())
g['ratio']=g.rms/g.raw
print(g.groupby(['signal','strong'])[['raw','rms','ratio']].agg(['min','max']).to_string(float_format='%.10f'))
print(g[g.block.isin(['2016','2018'])].to_string(index=False,float_format='%.10f'))
q=g.pivot(index=['branch','block','signal'],columns='strong',values='rms')
q['rel']=q[1]/q[0]
print(q.groupby('signal').rel.agg(['min','max']))
