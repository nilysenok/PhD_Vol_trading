import pandas as pd
def f(tag):return pd.read_csv(tag+'802.csv',float_precision='round_trip',dtype={'block':str})
a=f('summary');g=f('groups')
def rat(q):
 return q.assign(RF=q.R/q.F,DF=q.D/q.F,AF=q.A/q.F,RDR=q.RD/q.R,RAR=q.RA/q.R,PF=q.P/q.F,gap=q[['Bgain','Xgain']].min(1)-q.R)
a=rat(a);g=rat(g)
print(a[a.block.str.len()==4].round(9).to_string(index=False))
print(a[['RF','DF','AF','RDR','RAR','gap']].agg(['min','max']))
for (b,h),z in g.groupby(['block','h']):
 print(b,h)
 for axis,u in z.groupby('axis'):
  print(axis,len(u),*(sum(u[k]>.5) for k in ['RF','DF','AF','RDR','RAR']),u.loc[u.R.idxmax(),'key'],u.R.max(),u.R.max()/u.R.sum())
 print(z[z.axis=='t'][['key','RF','DF','AF','RDR','RAR','P']].to_string(index=False))
