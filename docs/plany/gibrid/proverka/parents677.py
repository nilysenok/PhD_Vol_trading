from score677 import *
a=load(D/'graph676.csv')
b=load(D/'graph677.csv')
for k in ['ticker','s','branch','block','ready','mask','n']:
 np.testing.assert_array_equal(a[k],b[k])
ok=b.ready==1
for col,old,m in [('FS','G',0),('FV','P',1/22),('FA','Q2',1/22)]:
 gap=abs(b[ok][col]-a[ok][old]-m)
 print(col,old,len(gap),gap.max())
 assert gap.max()<=1.e-12
assert (b[~ok].iloc[:,-14:]==0).all().all()
print('PASS')
