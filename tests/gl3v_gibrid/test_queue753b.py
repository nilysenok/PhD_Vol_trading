from decimal import Decimal as D,localcontext
from itertools import product
import numpy as np
from models_v2.gl3v.gibrid import queue753b as g,queue753 as f


def test_day_terms():
    p=list(map(D,['.2','.5','.125','.1']))
    mo=[0,0,1,1,1]
    result=g.terminal(p,mo,[1,2,3])
    for h,(law,tail) in result.items():
        check=[[D(0)]*3 for _ in p]
        rem=D(0)
        for bits in product([0,1],repeat=len(p)):
            mass=D(1)
            for x,b in zip(p,bits):
                mass*=x if b else 1-x
            days=[0]+[j+1 for j,b in enumerate(bits) if b]
            if len(days)<=h:
                rem+=mass
                continue
            t=days[h]
            for k,flag in enumerate([True,t-days[h-1]>=3,mo[t]!=mo[days[h-1]]]):
                if flag:
                    check[t-1][k]+=mass
        assert list(map(tuple,check))==law and rem==tail


def test_small_projection():
    with g.mp.workdps(55):
        a=g.mp.diag([10,1,0,4])
        r=list(g.projection(a,1,10))
        assert [x[:2] for x in r]==[(19,18),(19,19),(19,18)]
        assert r[1][2]==0 and r[0][2]==float(g.mp.sqrt(g.mp.mpf(1)/170))


def test_calendar():
    with localcontext() as ctx:
        ctx.prec=56
        days=[np.arange(16000,16100) for _ in range(17)]
        s=np.arange(16100,16104)
        tags,profiles=g.rows(s,days,16100)
        for h,tags_a,mass,U,tail,overlap in f.design(days,s,16100):
            np.testing.assert_array_equal(tags,tags_a)
            values=np.array([v[0] for v in profiles[h][100]],float)
            np.testing.assert_allclose(values[:,:22],U[:,0,17:],rtol=0.,atol=1.e-13)
            np.testing.assert_allclose(values[:,22:],mass[:,0],rtol=0.,atol=1.e-13)
            assert abs(float(max(t[1] for t in profiles[h][100]))-tail)<1.e-13
