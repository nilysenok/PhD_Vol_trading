import pandas as pd
def f(tag):return pd.read_csv(tag+'816.csv',float_precision='round_trip',dtype={'block':str})
a=f('ledger');g=f('groups');p=f('params');e=f('effects');d=f('days');c=f('switches')
print((d.groupby(['block','h','rule']).own.sum().unstack()*1e6).to_string())
print(c[(c.block.str.len()==4)&c.rule.isin(['ZP_J','ZM_J'])].to_string(index=False,float_format='%.10f'))
print(e[(e.block.str.len()==4)&(e.h==22)&(e.rule=='T0')].to_string(index=False,float_format='%.10f'))
print(p[(p.block=='2018')&(p.h==22)&(p.rule=='P_J')].slope.agg(['min','max']).to_string(float_format='%.10f'))
print(d[(d.date=='2018-03-07')&(d.h==22)].to_string(index=False,float_format='%.10f'))
for b in ['2016','2018']:
 r=g[(g.block==b)&(g.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
 z=a[(a.block==b)&(a.h==22)].set_index('rule')
 print(b, (z.loc[['XP','P_J','M_J','U_J'],['mae','rmse']]*1e4).to_string(float_format='%.10f'))
 for k,ref in zip(['U_J','P_J','M_J'],['O','T0','R']):
  w=r[ref]-r[k]
  print(k, (w>1.e-12).groupby(level=0).sum().to_dict(),w.at['ticker','VTBR'],w.loc['t'].to_dict())
  print(k, (z.loss[ref]-z.loss[[k,k[:-1]+'G',k[:-1]+'Dg']]).to_dict())
