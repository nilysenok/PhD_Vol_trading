from itertools import product
from bounds import count,bounds,union


def test_count():
    for values in [[-2,-1,2,2],[0,0],[1,1],[-2,-2],[-1,0,1,1,1]]:
        exact = sum(sum(x)<=0 for x in product(values,repeat=5))
        assert count(values,5)==(exact,len(values)**5)


def test_mask():
    zero = bounds([1.]*48,[False]*48)
    one = bounds([1.]*36,[True]*36)
    assert zero['low']==zero['ways']==48**16 and one['high']==0
    assert union(zero,one)['low']==48**16*36**12


def test_zero_boundary():
    s = bounds([.01,-.01,0.]*12,[True]*36)
    assert s['low']==0 and s['high']==s['ways']
    assert s['phase_active']==s['phase_negative']==[12]*3


def test_outlier():
    v = [0.]*48
    v[3] = 2.
    s = bounds(v,[True]*48)
    assert s['low']==s['high']==45**16
    assert s['phase_negative']==[15]*3 and s['omit1']==0
