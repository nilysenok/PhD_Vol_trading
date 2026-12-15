from audit679 import *
g=use('graph679')
assert (g.current!=1).all()
assert (g.days<=22).all() and (g.train<=22*51).all()
assert (g[g.ready==0].iloc[:,8:]==0).all().all()
for y in ('2016','2018'):
 a=g[(g.block==y)&(g.ready==1)]
 print(y,len(a),(a.beta1-a.beta2).abs().median())
 print(a[[s+i for i in 'SVA' for s in ('z','xz','del')]].abs().median().to_string(float_format='%.12f'))
print('PASS')
