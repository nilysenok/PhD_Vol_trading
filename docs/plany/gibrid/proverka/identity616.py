from score616 import *
k=['branch','block','h']
stats=load(D/'weights616.csv').set_index(k)
for file in (D/'freeze616.csv',P/'early_616/ledger.csv'):
 a=load(file).pivot(index=k,columns='rule',values='sha256')
 f=a.WR==a.F;e=a.WR==a.E
 print(file.name,'equal F',sum(f),'equal E',sum(e),'both',sum(e&f))
 assert (f|e).all()
 delta=stats.loc[a.index]
 delta=delta.q3-delta.q1-delta.q2
 assert (f[delta>0]).all() and (e[delta<0]).all()
 for label in 'SWJ':
  others=RULES[:9]+[label+'C']
  distinct=a[others].ne(a[label+'R'],axis=0).all(axis=1)
  print(label,distinct.groupby(level=[0,2]).sum())
