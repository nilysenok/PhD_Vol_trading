from run753 import *
from decimal import Decimal as Q,getcontext
getcontext().prec=60
seal('FREEZE753B.txt')
assert (D/'RUN753B_0.txt').read_bytes()==(D/'REPLAY753B_0.txt').read_bytes()
print('max defect',max(Q(line.split()[-1]) for line in (D/'RUN753B_0.txt').read_text().splitlines() if line.startswith('{')))
for tag,key in [('support',['branch','block','h','phase']),('gate',['branch','h','phase'])]:
 def sort(p):return pd.read_csv(p,dtype=str).set_index(key,verify_integrity=True).sort_index()
 a=sort(D/f'{tag}753B.csv');b=sort(P/f'early_753b/{tag}.csv')
 assert set(a)==set(b) and a.index.equals(b.index)
 for col in a:
  if col in ['rms','mean','square','tail']:
   pairs=[(Q(u),Q(v)) for u,v in zip(a[col],b[col])]
   absmax=max(abs(x-y) for x,y in pairs)
   rel=max(abs(x-y)/min(abs(x),abs(y)) if x!=y else 0 for x,y in pairs)
   print(tag,col,absmax,rel)
   assert max(absmax,rel)<=Q('1e-11')
  else:assert a[col].equals(b[col]),col
 print(tag,len(a),'confirmed')
 for side,old,fresh in [('own',sort(D/f'{tag}753.csv'),a),('primary',sort(P/f'early_753/{tag}.csv'),b)]:
  assert old.index.equals(fresh.index)
  for col in old:
   if col not in ['rms','mean','square','tail']:assert fresh[col].equals(old[col]),col
   else:
    pairs=[(Q(u),Q(v)) for u,v in zip(old[col],fresh[col])]
    print(tag,col,side,'A-B absolute',max(abs(x-y) for x,y in pairs),'relative',max(abs(x-y)/min(abs(x),abs(y)) if x!=y else 0 for x,y in pairs),'exceedances',sum(abs(x-y)>Q('1e-11')*min(abs(x),abs(y)) for x,y in pairs))
  print(side,'integer changes',0)
print('PASS')
