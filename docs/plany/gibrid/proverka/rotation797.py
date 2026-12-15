from pre797 import *
for old,new in [(D/'ledger796.csv',D/'ledger797.csv'),(P/'early_796/ledger.csv',P/'early_797/ledger.csv')]:
 def read(p,t):
  a=load(p)
  a=a[a.rule.str.startswith(t+'_')].copy()
  a.rule=a.rule.str[2:]
  return a.set_index(['branch','block','h','rule'],verify_integrity=True).sort_index()
 prev,z,v,e=read(old,'C'),read(new,'Z'),read(new,'V'),read(new,'E')
 for a,b in [(prev,z),(v,e)]:
  assert len(a)==216 and a.index.equals(b.index)
  print(new.relative_to(P),sum(a.sha256==b.sha256))
  for key in ['loss','mae','rmse']:
   peak=(a[key]-b[key]).abs().max()
   print(key,peak)
   assert peak<=1.e-11
