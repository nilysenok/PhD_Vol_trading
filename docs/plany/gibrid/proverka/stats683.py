from score683 import *
g=load(D/'graph683.csv')
print(g.agg({'n':['min','max'],'high':['min','max'],'ready':['min','max']}))
m=load(D/'ledger683.csv').pivot(index=['block','branch','h'],columns='rule',values='loss')
x=m[~m.index.get_level_values('block').str.contains('Q')]
print((pd.DataFrame(dict(sv=x.SR-x.VR,va=x.VR-x.AR,us=x.SU-x.SR,uv=x.VU-x.VR,ua=x.AU-x.AR))*1.e6).to_string())
print((m.SR-m.VR>1.e-10).groupby(['branch','h']).sum())
for y in ('2016','2018'):
 a=g[(g.block==y)&(g.h==22)]
 print(y,a[['Sp','Vu','Al','Au','Aa']].agg(['min','median','max']).to_string(float_format='%.10f'))
print('PASS')
