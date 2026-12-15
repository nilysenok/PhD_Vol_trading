from review653 import *
print(hashlib.sha256((P/'deep_653/ANALIZ.md').read_bytes()).hexdigest())
p=load(D/'params653.csv.gz')
p=p[(p.h==22)&p.block.isin(['2016','2018'])]
z0=p.groupby(['block','rule']).agg(n=('n','sum'),minn=('n','min'),maxn=('n','max'),days=('days','first'),maxd=('days','max'),changed=('changed','sum'),cap=('capped','sum'))
print(z0)
for y,n in [('2016',144),('2018',456)]:
 t=z0.loc[y]
 assert (t[['minn','maxn','days','maxd']]==n).all().all() and (t.n==17*n).all()
 assert (t.changed=={'2016':4250,'2018':4284}[y]).all() and not t.loc[['SR','VR','AR'],'cap'].any()
check(delta,[[-165,-399,-165],[-977,-1110,-2061],[-3832,-4382,-4375],[-2043,-1018,-1069],[-12652,-12670,-10432],[-4391,-4062,-3161]],0)
check([(loss[j+'E']-loss[j+'R'])*1e6 for j in 'SVA'],[[46,-335,216,-897,-426,-938],[-188,-468,-334,128,-445,-609],[46,-1419,-327,77,1793,292]],0)
assert (loss.VR<loss.VG).all()
t=loss.xs(22,level=1)
assert (t.VR>t.VL).all() and (t.VR>t.VU).all() and t.SR['2016']>t.SG['2016']
x=loss.loc['2018'];assert (x.AR>x.AC).all() and (x.AR>x.AG).all()
check((loss.AC-loss.AR)['2016',1]*1e6,3,0)
for y,n,k in [('2016',0,5),('2018',2,4)]:
 r=z.loc[(y,22,'VR')]
 check([r.within_date*1e6,r.between_date*1e6,r.level*1e6,r.cost*1e6],[76,60,-1138,3379] if y=='2016' else [68,-3466,429,1092],0)
 assert z.loc[(y,22,'AR'),'within_date']<0
 u=names(y,22)
 assert (u.loc['ticker'].VR>0).sum()==n and (u.loc['month'].VR>0).sum()==k and (u.loc['t']<0).all().all()
check([n16.loc[('month','2016-10'),'VR'],n16.loc[('ticker','MTLR'),'VR'],n18.loc[('month','2018-03'),'VR'],n18.loc[('ticker','RTKM'),'VR']],[-3111,-768,-1594,-785],0)
v=g[g.signal=='VR']
check(v.best_v*1e6,[726,300],0)
check(v[['false_up','up']],[[1343,1791],[1617,2247]],0)
assert (names('2018',5).loc['ticker']<0).all().all()
check(a[a.rule.isin(['XP','VR'])][['rmse','mae']]*1e4,[[4.833426,3.026214],[4.872400,3.075779],[7.951576,2.669094],[7.965016,2.690839]],6)
print('PASS')
