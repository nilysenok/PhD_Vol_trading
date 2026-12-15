from pre760 import *
def ext(tag):
 t=load(D/f'{tag}760.csv')
 return t[t.block.isin(['2016','2018'])]
l=ext('ledger');g=ext('groups');e=ext('effects');p=ext('params')
print(l.pivot(index=['block','h'],columns='rule',values='loss')[['XP','A','L','NI0','SI0','VI0']].to_string(float_format='%.8f'))
for (b,h),t in l.groupby(['block','h']):
 a=t.set_index('rule')
 print(b,h,'L vs XP',(a.loss.XP-a.loss.L)*1e6,'L vs A',(a.loss.A-a.loss.L)*1e6)
 print(e[(e.block==b)&(e.h==h)&e.rule.str.endswith('I0')].to_string(index=False,float_format='%.12f'))
 for k in signals:
  c0=k+'I0'
  print(k,((a.loss.loc[['XP','A','L',k+'G0',k+'S0']]-a.loss[c0])*1.e6).to_dict())
  print('vs XP',(a.loc['XP',['mae','rmse']]-a.loc[c0,['mae','rmse']]).to_dict())
  slopes=p[(p.block==b)&(p.h==h)&(p.signal==k)][list(NAMES)].values
  print(slopes.min(),slopes.max(),(slopes<0).sum())
  for ax in ['month','ticker','t']:
   c=g[(g.block==b)&(g.h==h)&(g.axis==ax)].pivot(index='key',columns='rule',values='dq')
   gain=(c.L-c[c0])*1.e6
   print(ax,len(gain),sum(gain>1.e-6),gain.to_dict())
print(p[['block','h','signal','th','te','tm','pooled','negative']].to_string(index=False,float_format='%.10f'))
print(load(D/'decision760.csv').to_string(index=False))
