from run792 import *
from math import sqrt
seal('FREEZE792.txt')
d=load('detail792.csv');s=load('summary792.csv')
for t in [d,s]:
 t['distance']=[sqrt(F(int(x),int(y)))/1e9 for x,y in zip(t.num,t.den)]
 print(len(t),sum(t.possible),sum(t.strict))
s['gap']=[float(F(int(x),int(y)))/1e18 for x,y in zip(s.gap_num,s.gap_den)]
for br in ['full','T2019']:
 a=s[s.branch==br];b=d[d.branch==br]
 print(a[a.block.str.len()==4].drop(columns=['num','den','gap_num','gap_den']).to_string(index=False,float_format=lambda x:f'{x:.12g}'))
 print(a.groupby(['channel','h']).agg({'possible':'sum','strict':'sum','pos':'max','neg':'max','personal':'max','gap':'max'}))
 print(b.groupby('ticker').strict.sum())
 print(b[(b.n==0)&(b.block!='2015Q1')].to_string(index=False))
