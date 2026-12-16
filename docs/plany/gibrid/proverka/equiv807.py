import pandas as pd
a=pd.read_csv('detail807.csv')
assert len(a)==306 and not a.duplicated(['branch','block','ticker']).any()
B=a.live>=22
D={'common':a.common>=22,'A':B & (a.interior>0)&(a.ap>0)&(a.an>0),'R':B & (a.rp>0)&(a.rn>0),'S':(a.common>=22)&(a.sp>0)&(a.sn>0)&(a.changed>0)}
for k,v in D.items():
 print(k,len(v),sum(B),sum(v),sum(B!=v),sum(B&~v),sum(v&~B))
 assert (B==v).all()
print('min',a[B].live.min(),a[B].common.min(),'max',a[~B].live.max(),a[~B].common.max())
print('PASS')
