from base606 import *
def ties(path):
 a=load(path)
 d=a[a.block.str.contains('Q')].pivot(index=['branch','block','h'],columns='rule',values='sha256')
 out={}
 for ch in 'FRL':
  tests=d[[ch+r for r in 'ANCGZE']+['B','XP']].eq(d[ch+'R'],axis=0)
  counts=tests.groupby(level=['branch','h']).sum()
  counts['A=N']=d[ch+'A'].eq(d[ch+'N']).groupby(level=['branch','h']).sum()
  out[ch]=counts
  print(path.name,ch);print(counts.to_string())
 return out
a=ties(D/'freeze606.csv');b=ties(A/'ledger.csv')
for c in a:assert a[c].equals(b[c])
model=load(D/'params606.csv')
m=model.pivot(index=['branch','block','h','ticker','signal','x'],columns='mode',values='phi')
for label in 'FRL':
 theta=m.query('signal==@label').reset_index().query('x==0')
 print(label,len(theta),'A-N zero',sum(abs(theta.A-theta.N)<=1.e-12),'A-C zero',sum(abs(theta.A-theta.C)<=1.e-12))
print('PASS')
