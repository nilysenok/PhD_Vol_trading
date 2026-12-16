import pandas as pd
a=pd.read_csv('detail811.csv')
b=pd.read_csv('blocks811.csv')
for y in ('2016','2018'):
 q=a[a.block==y]
 print(y,b[b.block==y][['O','S','T']].values)
 print(q['days M F E X W on ow sn sd D1 U1 D2 U2'.split()].sum().to_dict())
 print(q[q.ow==0][['ticker','phase']])
 print(q[q.ticker=='LSRG'].sn.min())
print(a[(a.tn<22)|(a.tw<2)|(a.tp==0)|(a.tm==0)][['block','ticker','phase','tn','tw','tp','tm']].to_string(index=False))
