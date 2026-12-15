from audit698 import *
a=load(D/'coeff698.csv')
b=load(D/'moments698.csv')
x=load(D/'dist698.csv')
print('min beta difference',x[x.control.str[-1].isin(list('GDCJ'))].db.min())
print('min action difference',x.maximum.min())
for tag in ('S','V','A','J'):
 sel=a[a.rule==(tag+'R' if tag!='J' else 'J')]
 r=sel[sel.ticker==NAMES[0]]
 print(r.pivot(index=['branch','block'],columns='h',values='b0').to_string(float_format='%.10f'))
 print((r.b0>0).groupby(r.h).sum())
print(a[(a.h==22)&a.block.isin(['2016','2018'])&~a.rule.isin(['K','U'])].groupby(['block','rule'])[['b0','bx','t0']].agg(['min','max','mean']).to_string(float_format='%.10f'))
assert load(D/'counts698.csv').capped.sum()==0
print('PASS')
