from pre819 import *
def read(name):return load(D/(name+'819.csv'))
a=read('ledger');outer=a[~a.block.str.contains('Q')]
print(outer.pivot(index=['block','h'],columns='rule',values='loss')[['XP','T0','O_J','C_J','D_J','L_J','H_J']].T.to_string(float_format=lambda x:f'{x:.5f}'))
for year in ('2016','2018'):
 t=outer[(outer.block==year)&(outer.h==22)].set_index('rule')
 print(year,t.loc[['C_G','C_Dg','C_J','O_J','XP'],['loss','days']].to_string(float_format=lambda x:f'{x:.9f}'))
 print(t.loss.XP-t.loss.C_J,t.loss.XP-t.loss.O_J,t.loss.C_J-t.loss.H_J)
 print((t.loc['C_J',['rmse','mae']]/t.loc[['XP','O_J'],['rmse','mae']]-1)*100)
 for k in ('effects','counts'):
  b=read(k);print(b[(b.block==year)&(b.h==22)&(b.rule=='C_J')].to_string())
 for rule,ref in [('C_J','O_J'),('D_J','C_J'),('L_J','C_J')]:
  s=read('groups');s=s[(s.block==year)&(s.h==22)].pivot(index=['axis','key'],columns='rule',values='dq')
  r=s[ref]-s[rule]
  d=read('days');u=d[(d.block==year)&(d.h==22)&(d.rule==rule)].set_index('date')
  print(rule,ref,t.loss[ref]-t.loss[rule],r.groupby(level=0).agg(['sum','count',lambda f:(f>0).sum()]))
  print(r.loc['t'].to_string(float_format=lambda x:f'{x:.9f}'), r.loc['ticker'][['IRAO','LKOH']].to_string(float_format=lambda x:f'{x:.9f}'))
  ix=year+('-03-07' if year=='2018' else '-10-18')
  print(ix,u.at[ix,'xp'],u.at[ix,'own'],u.at[ix,'xp']/u.xp.sum())
