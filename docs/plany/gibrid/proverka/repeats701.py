from audit701 import *
import sys
own=len(sys.argv)==1
def get(k):
 file=D/('freeze%d.csv'%k) if own else P/('early_%d'%k)/'ledger.csv'
 return load(file).pivot(index=['branch','block','h'],columns='rule',values='sha256')
a=get(701);b=get(699)
for k,ch in REPLAY.items():assert a[k].equals(b[ch])

assert a.SE.equals(a.VE) and a.VE.equals(a.AE) and a.SC.equals(a.VR) and a.VC.equals(a.SR)
print('PASS',len(a)*6,len(a)*2,len(a)*2)
