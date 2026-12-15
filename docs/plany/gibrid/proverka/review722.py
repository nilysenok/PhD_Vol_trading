from audit722 import *
def ext(tag):
 x=load(D/f'{tag}722.csv')
 return x[~x.block.str.contains('Q')]
p=ext('ledger');g=ext('gains');d=ext('decomposition');v=ext('params');c=ext('groups');s=ext('support')
w=p.pivot(index=['branch','h'],columns='rule',values='loss')
print(w.T.to_string(float_format='%.9f'))
print((w.subtract(w.XP,axis=0)*1e6).T.to_string(float_format='%.6f'))
print(d[d.h==22].to_string(index=False))
print(g[(g.h==22)&(g.parent=='XP')].to_string(index=False))
print(p[p.rule.isin(['AT','BT','CT','XP'])].to_string(index=False))
print(s.groupby(['block','channel'])[['full','p1','p5','p22','pairs']].sum())
print(v[v.part=='T'].groupby(['block','channel'])[['I','weight','theta','G','P']].agg(['min','max']).to_string())
print((w.loc[:,['AT','BT','CT']].subtract(w.XP,axis=0)).groupby(level='branch').mean())
for (b,h),z in p.groupby(['block','h']):
 print(b,h,z.n.iloc[0],z.days.iloc[0],z.loc[z.loss.idxmin(),'rule'])
 for a,r in FAM.items():
  sub=c[(c.block==b)&(c.h==h)&(c.n>0)].pivot(index=['axis','key'],columns='rule',values='dq')
  y=sub.XP-sub[r];t=y.xs('ticker');m=y.xs('month');state=y.xs('t')
  print(b,h,r,(t>0).sum(),t.idxmax(),t.max(),t.idxmin(),t.min(),(m>0).sum(),len(m),state.to_dict())
print('PASS')
