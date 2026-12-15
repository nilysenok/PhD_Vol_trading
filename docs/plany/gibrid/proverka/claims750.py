from run750 import *
x=load(D/'support750.csv')
print('DH',x.DH_days.max(),x.DH_sum.max(),x.DH_equal.max())
print('missing l5')
print(x[x.l5==0].iloc[:,:10].to_string(index=False))
z=x[(x.ticker=='all')&x.block.isin(['2015Q1','2016','2018'])]
print(z.to_string(index=False))
q=x[(x.ticker!='all')&x.block.isin(['2015Q1','2016','2018'])]
for (b,h,k),t in q[q.branch.eq('full')|q.block.eq('2018')].groupby(['block','h','base']):
 print(b,h,k,'min',t.l5.min(),list(t[t.l5==t.l5.min()].ticker),'max',t.l5.max(),'zero l22',t[t.l22==0].ticker.tolist())
