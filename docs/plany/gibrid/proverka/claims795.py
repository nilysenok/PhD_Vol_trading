from run795 import *
seal('FREEZE795.txt')
d=pd.read_csv('detail795.csv')
b=pd.read_csv('blocks795.csv')
for br,g in d.groupby('branch'):
 q=b[b.branch==br]
 print(br,q.days.sum()*17)
 for tag,v in [('all',g),('quarters',g[g.block.str.contains('Q')]),('outer',g[~g.block.str.contains('Q')])]:
  print(tag)
  a=v.iloc[:,3:];print(a.agg(['min','max','sum']).to_string())
  print(v[v.both==v.both.min()][['ticker','block','both']].head())
  if tag=='outer':print(v.to_string(index=False))
 print('gaps',g[g.own<g.donors].to_string(index=False))
