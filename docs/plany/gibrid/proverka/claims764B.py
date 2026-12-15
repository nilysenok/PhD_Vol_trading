from pre764B import *
def ext(tag):
 t=load(D/f'{tag}764B.csv')
 return t[t.block.isin(['2016','2018'])]
l=ext('ledger');g=ext('groups');e=ext('effects');p=ext('params')
for (b,h),t in l.groupby(['block','h']):
 a=t.set_index('rule')
 print(b,h,a.loc['XP',['loss','rmse','mae']].to_dict())
 print(e[(e.block==b)&(e.h==h)&e.rule.str.endswith('_J')].to_string(index=False,float_format='%.10f'))
 for k in channels:
  c0=k+'_J'
  print(k,((a.loss['XP']-a.loss.loc[[k+'_'+v for v in models]])*1.e6).to_dict())
  print('vs XP',(a.loc['XP',['mae','rmse']]-a.loc[c0,['mae','rmse']]).to_dict())
  for ax in ['month','ticker','t']:
   c=g[(g.block==b)&(g.h==h)&(g.axis==ax)].pivot(index='key',columns='rule',values='dq')
   gain=(c.XP-c[c0])*1.e6
   print(ax,len(gain),sum(gain>1.e-6),gain.to_dict())
print(p.groupby(['block','h','signal'])[['J','G','H','N','M']].agg(['min','max']).to_string())
print(load(D/'decision764B.csv').to_string(index=False))
print(load(D/'effects764B.csv').groupby('rule').cap.sum())
