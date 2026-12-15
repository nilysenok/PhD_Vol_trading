from review656 import *
print(hashlib.sha256((P/'deep_656/ANALIZ.md').read_bytes()).hexdigest())
gg=external('graph').groupby('block')
check(gg.peaks.mean(),[11.71,11.99])
check(gg.positions.mean()*100/768,[90.85,97.39])
check(delta,[[-15,-209,51],[-80,-307,-75],[111,-316,-284],[314,-269,-27],[141,3983,1158],[5030,1988,2641]],0)
t=loss.xs(22,level=1)*1e6
check(t[['SL','SE','SG','SU','SC']].sub(t.SR,axis=0),[[104,264,-69,199,365],[4894,-1489,748,2931,3755]],0)
print(z.xs(22,level=1).drop(columns=['branch'])*1e6)
for y,expected,win in [('2016',[185,-50,24,48,-98],10),('2018',[-237,5922,654,1571,4351],14)]:
 u=z.loc[(y,22,'SR')]
 check([u.level*1e6,u.sorting*1e6,u.cost*1e6,u.within_date*1e6,u.between_date*1e6],expected,0)
 nm=names(y,22)
 assert (nm.loc['ticker'].SR>0).sum()==win and (nm.loc['month'].SR>0).sum()==7 and (nm.loc['t'].SR>0).all()
s=g[g.signal=='SR']
check([s.iloc[-1].best_v*1e6,n18.loc[('month','2018-03'),'SR'],n18.loc[('t','0'),'SR']],[3451,3801,4498],0)
for y,expected in [(n16,('TATN','PHOR',-31,49)),(n18,('HYDR','MTLR',-127,2168))]:
 x=y.loc['ticker'].SR
 assert (x.idxmin(),x.idxmax())==expected[:2]
 check([x.min(),x.max()],list(expected[2:]),0)
for m,l0,c0 in [('VR',[802,-1007,111],[5015,2374]),('AR',[251,-394,141],[3372,557])]:
 u=z.loc[('2016',22,m)];v0=z.loc[('2018',22,m)]
 check([u.sorting*1e6,u.level*1e6,u.cost*1e6],l0,0)
 check([v0.sorting*1e6,v0.cost*1e6],c0,0)
 assert (n16.loc['t'][m]<0).all()
 assert names('2018',5).loc[('month','2018-04'),m]>delta.loc[('2018',5),m]
p=external('params')
k=p[(p.h==22)&p.rule.str.endswith('R')]
assert not k.capped.any() and (k.changed==k.ready).all()
check(s[['up','false_up']],[[1627,1226],[1849,1301]],0)
print('false cost',s.cost*1e6)
check([z.loc[(y,1,'SR'),'within_date']*1e6 for y in ['2016','2018']],[-10,950],0)
check(a[a.rule.isin(['XP','SR','VR','AR'])][['rmse','mae']]*1e4,[[4.8334,3.0262],[4.8326,3.0242],[4.8366,3.0392],[4.8358,3.0313],[7.9516,2.6691],[7.9420,2.6588],[7.9459,2.6494],[7.9469,2.6646]],4)
assert not d.outer.any() and d.wins.sum()==1 and d[(d.branch=='T2019')&(d.signal=='V')&(d.h==1)].wins.item()==1
print('PASS')
