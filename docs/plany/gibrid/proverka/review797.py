from release797 import *
seal('FREEZE797.txt')
a,e,g,l,p,d=[load(k+'797.csv') for k in ['contrasts','effects','groups','ledger','params','decision']]
for b in ['2016','2018']:
 for h in H:
  def part(x):return x[(x.block==b)&(x.h==h)]
  u=part(l).set_index('rule')
  print(b,h,u.loss.V_J-u.loss.G_J)
  for j in ('J','Dg'):
   print(j,np.diff(u.loc[[k+'_'+j for k in 'ZIMV'],'loss']))
  print((100*(u.loc[[k+'_J' for k in 'IMV'],['mae','rmse']]/u.loc['XP',['mae','rmse']]-1)).to_string())
  if h!=22:continue
  t=part(e).set_index('rule')
  print('linear',(t.signal+t.offset).loc[['Z_J','V_J']].to_dict(),t.cost.loc[['Z_J','V_J']].to_dict())
  print(part(a).set_index('rule').loc['V_J'].to_dict())
