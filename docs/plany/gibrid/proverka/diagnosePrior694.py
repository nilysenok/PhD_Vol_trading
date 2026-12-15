from audit694 import *
keys=['branch','block','ticker','h']
new=load(D/'coeff694.csv')
old=load(D/'coeff693.csv')
for a,b in OLD.items():
 x=new[new.rule==a].set_index(keys).sort_index()
 y=old[old.rule==b].set_index(keys).sort_index()
 assert x.index.equals(y.index)
 for col in ['b0','bx','bz','bu','t0','tx','tz','tu']:
  print(a,b,col,(x[col]!=y[col]).sum(),abs(x[col]-y[col]).max())
