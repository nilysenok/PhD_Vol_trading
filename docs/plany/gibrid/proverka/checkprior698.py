from audit698 import *
keys=['branch','block','ticker','h']
new=load(D/'coeff698.csv')
old=load(D/'coeff693.csv')
for a,b in OLD.items():
 x=new[new.rule==a].set_index(keys).sort_index()
 y=old[old.rule==b].set_index(keys).sort_index()
 cols=['b0','bx','bz','bu','t0','tx','tz','tu']
 assert x.index.equals(y.index)
 print(a,sha(x[cols]),b,sha(y[cols]))
 assert sha(x[cols])==sha(y[cols])
print('PASS')
