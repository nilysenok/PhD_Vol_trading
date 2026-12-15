from audit705 import *
def ext(tag):
 x=load(D/(tag+'705.csv'));return x[~x.block.str.contains('Q')]
m=ext('mass')
p=ext('ledger');g=ext('gains');d=ext('decomposition')
w=p.pivot(index=['branch','h'],columns='rule',values='loss')
print(w.T.to_string(float_format='%.9f'))
print((w.subtract(w.XP,axis=0)*1e6).T.to_string(float_format='%.6f'))
print(m.groupby(['block','h','j'])[['peak','effective']].agg(['min','median','max']).to_string())
print(d[d.h==22].to_string(index=False))
print(g[g.h==22].to_string(index=False))
print(p[p.rule.isin(['C00','CP0','CPM','XP','000'])].to_string(index=False))
