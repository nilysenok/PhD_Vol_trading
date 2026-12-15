from run747 import *
g=load(D/'geometry747.csv')
q=g[g.days>0]
print(q[['rank18','rank34','raw34','raw50','proj34','proj50']].value_counts())
print('totals',len(q),q.lost.sum(),q.zero.sum(),q.weak.sum(),q.strong.sum())
print(g[g.block.isin(['2015Q2','2016','2018'])&(g.signal=='M')].iloc[:,:12].to_string(index=False))
print(g.groupby('signal')[['ratio','lower','upper']].agg(['min','max']).to_string())
print(g[~g.block.str.contains('Q')].loc[:,['block','h','signal','ratio','lower','upper']].to_string(index=False))
print(g[g.signal=='M'].groupby(['h','branch'])['lost'].agg(['sum','max']))
print(g.groupby(['signal','h']).agg({'ratio':['min','max'],'lower':'min','upper':'max'}))
print(load(D/'decision747.csv').groupby('mode').passed.sum())
