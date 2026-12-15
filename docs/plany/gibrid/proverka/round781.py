from run781 import *
from decimal import Decimal
seal('FREEZE781.txt')
x=pd.read_csv('main781.csv',dtype=str)
a=load('gate781.csv')
doc=(P/'deep_781/ANALIZ.md').read_text()
for (b,h),t in x[x.block.isin(['2016','2018'])].groupby(['block','h']):
 row=[b,h]
 for k in ['X','I']:
  z=t.set_index('channel').loc[k]
  for i,q in enumerate('RC'):
   res=Decimal(z[q])/(272*int(z.n)**(i+1)*10**24)
   row.append(f'{res:.7f}'.replace('.',',').replace('-','−'))
 print(*row)
 assert any(s.split()==row for s in doc.splitlines())
print(a[(a.h==22)&(a.channel.isin(['PHOR','I']))].to_string(index=False))
for row in a.itertuples():
 y=x[(x.branch==row.branch)&(x.h==str(row.h))&(x.channel==row.channel)]
 assert len(y)==(5 if row.branch=='full' else 13)
 for q in 'RCZ':
  v=list(map(int,y[q]))
  st=[k for k in [1,-1] if v[-1]*k>0 and sum(k*z>0 for z in v[:-1])>=(3 if row.branch=='full' else 9)]
  assert sum(st)==getattr(row,q)
print(a[['R','C','Z']].abs().sum())
print('PASS')
