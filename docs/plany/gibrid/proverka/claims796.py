from release796 import *
seal('FREEZE796.txt')
a,e,g,l,p,d=[load(k+'796.csv') for k in ['contrasts','effects','groups','ledger','params','decision']]
print(d.to_string(index=False))
print(p[p.grad==p.grad.max()].iloc[0].to_dict())
print(p[(p.rows<22)&(p.rows>0)].groupby(['branch','block','h','ticker']).rows.min().to_dict())
for b in ['2016','2018']:
 for h in H:
  def part(x):return x[(x.block==b)&(x.h==h)]
  print(b,h)
  u=part(l).set_index('rule')
  print(u[['loss','mae','rmse']].to_string(float_format=lambda x:f'{x:.12g}'))
  for x in [a,e]:print(part(x).to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  for axis in ['ticker','month','t']:
   q=part(g);q=q[q.axis==axis].pivot(index='key',columns='rule',values='dq')
   for k,r in [(f+'_J',r) for f in 'ACT' for r in ['XP','O_J',f+'_Dg']]+[('C_J','X_J'),('T_J','Yc_J')]:
    w=q[r]-q[k]
    print(axis,k,r,len(w),sum(w>1.e-12),sum(w< -1.e-12),w.sum(),w.nlargest(2).to_dict(),w.nsmallest(2).to_dict())
