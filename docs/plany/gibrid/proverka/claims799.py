from run799 import *
seal('FREEZE799.txt')
d=load('detail799.csv');m=load('moments799.csv')
for br,g in d.groupby('branch'):
 t=m[m.branch==br]
 for label,u in [('all',g),('outer',g[~g.block.str.contains('Q')])]:
  v=t[t.block.isin(u.block)]
  print(br,label,u.sum(numeric_only=True).to_dict())
  print(v.groupby('h').sum(numeric_only=True).to_string())
  print(v.groupby('h').min(numeric_only=True).to_string())
  print(u.groupby('ticker').sum(numeric_only=True).to_string())
 print(g.groupby('block').sum(numeric_only=True).to_string())
