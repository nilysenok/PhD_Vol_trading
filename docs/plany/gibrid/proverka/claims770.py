from pre770 import *
l,e,g,d=[load(D/f'{x}770.csv') for x in ('ledger','effects','groups','decision')]
print(d.to_string(index=False))
z=e[e.block.isin(['2016','2018'])].copy()
z.iloc[:,9:]*=1e6
print(z.to_string(index=False,float_format='%.4f'))
for (b,h),t in g.groupby(['block','h']):
 a=l[(l.block==b)&(l.h==h)].set_index('rule')
 for k in 'LHR':
  f=k+'_F'
  print(b,h,k,'XP→F,M→F, MAE, RMSE',*((a.loss.loc[r]-a.loss.loc[f])*1e6 for r in ['XP',k+'_M']),(a.mae.loc['XP']-a.mae.loc[f])*1e6,(a.rmse.loc['XP']-a.rmse.loc[f])*1e6)
  for axis,tab in t.groupby('axis'):
   p=tab.pivot(index='key',columns='rule',values='dq')
   print(axis,*[str((p[r]>p[f]).sum())+'/'+str(len(p)) if axis!='t' else list((p[r]-p[f])*1e6) for r in ['XP',k+'_P']])
