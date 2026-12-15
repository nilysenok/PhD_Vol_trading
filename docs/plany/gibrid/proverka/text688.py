from claims688 import *
q=p.query('h==22')
for k,t in zip('SVA',[[[-158,-50,-132,413,451],[-414,-87,-63,-20,83]],[[-2210,-503,-884,-340,-302],[-2666,-340,-120,-77,25]],[[-1911,-514,-635,-91,-53],[-2725,-389,27,71,173]]]):
 eq((q[[k+'E',k+'L','U','K','J']].sub(q[k+'R'],axis=0)*1.e6).round(),t)
 assert (q[k+'G']<q[k+'R']).all() and (q.C>q[k+'R']).all()
 assert (q[k+'D']-q[k+'R']).iloc[0]>0 and (q[k+'D']-q[k+'R']).iloc[1]<-.01
eq(d[d.signal=='SR'].mean_b.round(5),[.24149,.14862])
eq((ext('decomposition').query("h==1 and signal=='SR'")[['level','sorting','cost','within_date']]*1.e6).round(),[[10692,1068,7863,783],[-4610,-189,5167,871]])
assert '11 passed' in (P/'deep_688/tests_688.txt').read_text()
assert 139882+1296==141178
print('text PASS')
