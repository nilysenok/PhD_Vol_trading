import pandas as pd
a=pd.read_csv('detail812.csv')
m=a.groupby(['branch','block','phase']).sum(numeric_only=True)
assert (m.Au==m.Av).all()
assert (m.Ln==2*m.Lu).all() and (m.Lv==2*m.Lp).all()
print('PASS symmetry',len(m))
for period in ['2016','2018']:
 q=a[a.block==period]
 print(period)
 for k in 'ALC':
  n=q[k+'nz'];p=q[k+'plus'];m=q[k+'minus'];f=q[k+'free']
  print(k,'min active',n.min(),'min free',f.min(),'min plus minus',p.min(),m.min(),'free zero',sum(f-p-m))
