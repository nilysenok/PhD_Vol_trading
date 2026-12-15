from audit695 import *
import sys
own=len(sys.argv)==1
def get(k):
 file=D/('freeze%d.csv'%k) if own else P/('early_%d'%k)/'ledger.csv'
 return load(file).pivot(index=['branch','block','h'],columns='rule',values='sha256')
a=get(695);b=get(693)
for k,ch in OLD.items():assert a[k].equals(b[ch])
assert a.VE.equals(a.SR) and a.AE.equals(a.VR)
print('PASS',len(a)*3,len(a)*2)
