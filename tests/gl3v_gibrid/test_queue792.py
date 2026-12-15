from fractions import Fraction as F
from itertools import product
from models_v2.gl3v.gibrid import queue792 as r


def test_strict_cases():
    parts=[((2,0),{0:(2,0),1:(-1,0)}),((2,0),{0:(-1,0),1:(2,0)})]
    _,_,g=r.panel(parts)
    assert r.closest(g['S'])==(3,0) and r.closest(g['I'])==(0,0)
    people,_,g=r.panel([((4,0),{}),((-1,0),{})])
    assert all(r.closest(a)!=r.ZERO for a in people)
    assert r.closest(g['I'])==(3,0) and r.closest(g['P'])==r.ZERO
    assert r.closest(r.hull([(1,0),(0,1)]))==(F(1,2),F(1,2))
    assert r.hull([(0,0),(0,0),(2,2),(1,1)])==[(0,0),(2,2)]
    assert r.closest(r.hull([(1,0),(-1,1),(0,-1)]))==r.ZERO
    assert r.statistics([r.ZERO],0)[0]['strict']==0


def test_exact_sum():
    parts=[((k,k+2),{j:(j*k-j,j+k*k) for j in range(3)}) for k in range(4)]
    people,joint,groups=r.panel(parts)
    assert groups['I']==r.hull((sum(x),sum(y)) for v in product(*people) for x,y in [zip(*v)])
    dist=[r.statistics(h,2)[2] for h in groups.values()]
    assert dist[0]>=dist[1]>=dist[2]
    _,_,zero=r.panel([(r.ZERO,{})]*17)
    assert all(v==[r.ZERO] for v in zero.values())


def test_rounding():
    assert list(r.forces([(1,r.UNIT),(0,1)],[(1,1)]*2))==[0,0]
    assert list(r.forces([(3,r.UNIT),(0,1)],[(1,1)]*2))==[2,-2]
    vals=[(j-24,10**11+j) for j in range(60)]
    mean=sum(F(*x) for x in vals)/len(vals)
    rates=[(j**3-500,37) for j in range(len(vals))]
    assert list(r.forces(vals,rates))==[round((F(*x)-mean)*F(*a)*r.UNIT) for x,a in zip(vals,rates)]


def test_changes():
    inputs=[(j*100,j*20-30) for j in range(32)]
    dates=[list(range(j,j+23))+[j+45] for j in range(32)]
    y=[j+1 for j in range(32)]
    base,drops=r.personal(inputs,dates,y,[1]*32)
    assert drops[0]==(0,0)
    assert drops[60]!=r.ZERO
    assert sum(x for x,z in drops.values())==24*base[0]
    assert sum(z for x,z in drops.values())==24*base[1]
    assert r.personal(inputs[:15],dates[:15],y[:15],[1]*15)==(r.ZERO,{})
