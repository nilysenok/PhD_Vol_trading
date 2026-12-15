from run798 import *
seal('FREEZE798.txt')
d=load('detail798.csv')
b=load('blocks798.csv')
for br,g in d.groupby('branch'):
 t=b[b.branch==br]
 print(t.drop(columns='sha256').to_string(index=False))
 for tag,v in [('all',g),('quarters',g[g.block.str.contains('Q')]),('outer',g[~g.block.str.contains('Q')])]:
  print(tag)
  a=v.iloc[:,3:];print(a.agg(['min','max','sum']).to_string())
  print(v[v.live==v.live.min()][['ticker','block','live']].head())
  if tag=='outer':print(v.to_string(index=False))
 print(g.groupby('ticker').sum(numeric_only=True).to_string())
 print(g.groupby('block').sum(numeric_only=True).to_string())
