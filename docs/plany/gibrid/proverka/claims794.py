from release794 import *
seal('FREEZE794.txt')
a,e,g,l,p,d,m=[load(k+'794.csv') for k in ['activity','effects','groups','ledger','params','decision','usage']]
print(d.to_string(index=False))
u=load('ledger791.csv').query("rule=='U'")
v=l.query("rule=='U'")
assert u.sha256.tolist()==v.sha256.tolist() and len(v)==54
for b in ['2016','2018']:
 for h in H:
  def part(x):return x[(x.block==b)&(x.h==h)]
  print(b,h)
  u=part(l).set_index('rule')
  print('accepted',part(m).accepted.iloc[0])
  print(u[['loss','mae','rmse']].to_string(float_format=lambda x:f'{x:.12g}'))
  for x in [a,e]:print(part(x).to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  for axis in ['ticker','month','t']:
   q=part(g);q=q[q.axis==axis].pivot(index='key',columns='rule',values='dq')
   for k,r in [('L','N'),('L','U'),('L','XP'),('F','N'),('F','XP'),('R','L'),('R','XP'),('R','U')]:
    w=q[r]-q[k]
    print(axis,k,r,len(w),sum(w>1.e-12),sum(w< -1.e-12),w.sum(),w.nlargest(2).to_dict(),w.nsmallest(2).to_dict())
