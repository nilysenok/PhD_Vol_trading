from pre773 import *
l,e,g,d,a=[load(D/f'{x}773.csv') for x in ('ledger','effects','groups','decision','params')]
print(d.to_string(index=False))
z=e[e.block.isin(['2016','2018'])].copy()
for c in ['linear','price','gain','negative','calibration','isolated','top','bottom']:z[c]*=1e6
print(z.to_string(index=False,float_format='%.4f'))
print(a[a.block.isin(['2016','2018'])].groupby(['block','h','signal'])[['bound','ideal','vnorm','tnorm','maximum']].mean().to_string())
print((a.bound<0).groupby(a.signal).sum())
for (b,h),t in g.groupby(['block','h']):
 tab=l[(l.block==b)&(l.h==h)].set_index('rule')
 print(b,h,tab[['loss','mae','rmse']].to_string(float_format='%.10f'))
 for k in 'CSDL':
  f=k+'_F'
  print(b,h,k,'XP→F,M→F, MAE, RMSE',*((tab.loss.loc[r]-tab.loss.loc[f])*1e6 for r in ['XP',k+'_M']),(tab.mae.loc['XP']-tab.mae.loc[f])*1e6,(tab.rmse.loc['XP']-tab.rmse.loc[f])*1e6)
  for axis,sub in t.groupby('axis'):
   p=sub.pivot(index='key',columns='rule',values='dq')
   print(axis,*[str((p[r]>p[f]).sum())+'/'+str(len(p)) if axis!='t' else list((p[r]-p[f])*1e6) for r in ['XP','F0','C_F']])
