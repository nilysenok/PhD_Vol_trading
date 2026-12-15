from numbers678 import *
print(hashlib.sha256((P/'deep_678/ANALIZ.md').read_bytes()).hexdigest())
eq=np.testing.assert_array_equal
gr=ext('graph').groupby('block')[['available','positions','broad','own']].sum()
print(gr)
eq(gr,[[210886,210878,69733,22979],[218168,218168,73599,24707]])
eq(u[['SR','VR','AR']].round(),[[81,-100,14],[3,54,-406],[211,-595,-652],[485,-604,-7],[448,4108,-155],[1867,-85,5408]])
eq(((z.SL-z.SR)*1e6).iloc[[2,4,5]].round(),[235,-79,2040])
eq((u.SU).iloc[[2,5]].round(),[-1099,-833])
assert round((z.VE-z.VR).iloc[4]*1e6)==-624
eq(((z.AL-z.AR)*1e6).iloc[[2,5]].round(),[-572,5429])
eq(((z.AG-z.AR)*1e6).iloc[[2,5]].round(),[-538,571])
eq((l[['rmse','mae']]*1.e4).values.reshape(2,4,2).transpose(0,2,1).reshape(4,4).round(4),[[4.8334,4.8336,4.8390,4.8372],[3.0262,3.0197,3.0108,3.0305],[7.9516,7.9480,7.9502,7.9424],[2.6691,2.6650,2.6587,2.6629]])
assert q.capped.sum()==0
eq(q.xs('SR',level='rule').theta.round(6),[-.035785,.022070])
eq(r[e.signal=='SR'][['level','sorting','cost']].round(),[[1104,-273,620],[-99,2219,253]])
eq(r.iloc[4,:3].round(),[-582,2942,2444])
eq(r[e.signal=='AR'][['within_date','between_date']].round(),[[-165,89],[1347,4800]])
a=g[g.signal=='AR']
eq(a[['up','false_up']],[[2094,1570],[1843,1295]])
eq((a[['cost','best_v']]*1e6).round(),[[-3693,64],[-4096,3896]])
print('all PASS')
