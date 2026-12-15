from base607 import *
def ties(path):
 a=load(path)
 d=a[a.block.str.contains('Q')].pivot(index=['branch','block','h'],columns='rule',values='sha256')
 out={}
 for ch in 'IMB':
  tests=d[[ch+r for r in 'APQCDZE']+['B','XP']].eq(d[ch+'R'],axis=0)
  counts=tests.groupby(level=['branch','h']).sum()

  out[ch]=counts
  print(path.name,ch);print(counts.to_string())
 return out
a=ties(D/'freeze607.csv');b=ties(A/'ledger.csv')
for c in a:assert a[c].equals(b[c])
print('PASS')
