from audit689 import *
import sys
own=len(sys.argv)==1
def get(k):
 file=D/('freeze%d.csv'%k) if own else P/('early_%d'%k)/'ledger.csv'
 return load(file).pivot(index=['branch','block','h'],columns='rule',values='sha256')
a=get(689);b=get(688)
for label in 'SVA':assert a[label+'C'].equals(b[label+'R'])
assert a.U.equals(b.U)
print('PASS',len(a)*4)
