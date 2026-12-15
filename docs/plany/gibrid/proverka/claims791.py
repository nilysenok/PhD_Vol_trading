from release791 import *
seal('FREEZE791.txt')
a,e,g,l,p,d=[load(k+'791.csv') for k in ['activity','effects','groups','ledger','params','decision']]
assert len(d)==24 and not d.passed.any() and not d.outer.any() and max(d.names)==max(d.wins)==1
for b in ['2016','2018']:
 for h in H:
  def part(x):return x[(x.block==b)&(x.h==h)]
  u=part(l).set_index('rule')
  print(b,h,*[f'{u.loss[k]:.6f}' for k in ['XP','Z','D','U']])
  assert u.loss.XP>max(u.loss[list('VDMU')])
  print('vs xp',u.loss.XP-u.loss.C,'metric',1-u.loc['U',['mae','rmse']].to_numpy()/u.loc['XP',['mae','rmse']].to_numpy())
  if h!=22:continue
  print('Z-D, U-Z',u.loss.Z-u.loss.D,u.loss.U-u.loss.Z)
  print(part(e).query("rule in ('U','UF')").to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  r=part(a).query("rule=='U'")
  print('delta',u.loss.U-u.loss.UF,r.to_string(index=False,float_format=lambda x:f'{x:.12g}'))
  pp=part(p)
  print('active',pp[(pp.t1!=0)|(pp.t2!=0)].groupby('rule').size().to_dict())
  for axis in ['ticker','month','t']:
   q=part(g);q=q[q.axis==axis].pivot(index='key',columns='rule',values='dq')
   w=q.XP-q.U
   print(axis,len(w),sum(w>1e-12),w.sum(),w.nlargest(3).to_dict())
