from review654 import *
print(hashlib.sha256((P/'deep_654/ANALIZ.md').read_bytes()).hexdigest())
check(delta,[[-13.2,-28.9,-189.9],[-35.7,27.3,-943.6],[-5.6,24.4,-.6],[60.6,165.8,38.5],[-126.5,-19.9,371.3],[18.5,165.6,16.2]],1)
g0=external('graph')
for y,nn,m,freq,med,dec,months in [('2016',3799,4284,88.68,[.064,.063],[1.8,28.6,-2.9,3.0],6),('2018',3851,4318,89.18,[.065,.068],[-.1,138.0,44.1,16.4],7)]:
 t=g0[g0.block==y]
 assert t.complete.all() and (t.n==22).all() and len(t)==m and t.ready.sum()==nn
 check(100*t.ready.mean(),freq)
 check(t[t.ready>0][['distL','distU']].median(),med,3)
 r=z.loc[(y,22,'VR')]
 check([r.level*1e6,r.within_date*1e6,r.between_date*1e6,r.cost*1e6],dec,1)
 nm=names(y,22)
 assert (nm.loc['ticker'].VR>0).sum()==11 and (nm.loc['month'].VR>0).sum()==months
t=loss.xs(22,level=1)*1.e6
check([(t.VR-t.VL)['2016'],(t.VR-t.VE)['2018'],(t.VR-t.VG)['2018']],[190,92,128],0)
s0=z.loc[('2018',22,'SR')];a0=z.loc[('2018',22,'AR')]
assert s0.within_date>0>s0.between_date and a0.within_date<0<a0.between_date
assert (n16.loc['t'].VR>0).all()
check([n16.loc[('ticker','MTSS'),'VR'],n16.loc[('ticker','LSRG'),'VR'],n18.loc[('t','1'),'VR'],n18.loc[('t','0'),'VR'],n18.loc[('month','2018-06'),'VR']],[31.2,-13.6,256.1,-90.4,206.7],1)
u=n18.loc['ticker'].VR
assert u.idxmin()=='ALRS' and u.idxmax()=='RTKM'
check([u.max(),u.min()],[82.2,-51.8],1)
v=g[g.signal=='VR']
check(v.iloc[-1].best_v*1e6,175.3,1)
check(v[['up','false_up']],[[1830,1368],[1890,1343]],0)
p=external('params');assert not p[(p.h==22)&p.rule.str.endswith('R')].capped.any()
check(a[a.rule.isin(['XP','VR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.833405,3.026174],[7.951576,2.669094],[7.951346,2.669016]],6)
print('common winning names',set(n16.loc['ticker'].VR[n16.loc['ticker'].VR>0].index)&set(u[u>0].index))
print('PASS')
for y,n,k in [('2016',204,0),('2018',196,1)]:
 complete=g0[g0.block==y].groupby('s').ready.sum()
 assert (complete<17).sum()==n and (complete==0).sum()==k
assert len(set(n16.loc['ticker'].VR[n16.loc['ticker'].VR>0].index)&set(u[u>0].index))==6
print('additional PASS')
