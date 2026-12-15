from fractions import Fraction as F
from models_v2.gl3v.gibrid import queue793 as r


def test_recipient():
    parts=[((5,1),{5:(3,4)}), ((1,1),{1:(0,2)}), ((3,2),{1:(1,0),3:(2,-1)})]
    _,first=r.contributions(parts)
    parts[0]=((-100,16),{1:(-3,-7),2:(3,4)})
    _,second=r.contributions(parts)
    for k in 'LFB':
        assert first[0][k]==second[0][k]
    assert first[0]['S']!=second[0]['S']
    for i,recip in enumerate(second):
        keep=[x for j,x in enumerate(parts) if i!=j]
        raw=[]
        for omit in [-1,0,1]:
            for day in [-1,1,2,3]:
                pts=[r.sub(v,d.get(day,r.ZERO)) for j,(v,d) in enumerate(keep) if j!=omit]
                raw.append(tuple(map(sum,zip(*pts))))
        assert r.hull(raw)==recip['B']


def test_direction():
    assert r.direction((F(6,7),F(-3,14)))==(4,-1)
    assert r.direction(r.ZERO)==r.ZERO
    for h in [[(3,5)],[(1,0),(0,1)],[(1,3),(-1,4),(2,5)]]:
        d=r.statistics(h,0)[2]
        v,s,_=r.compare(h,h,0,0,d)
        assert s==1 and v['r']>0
    v,s,_=r.compare([(-3,0)],[(1,0)],1,1,F(1))
    assert v['r']==-1 and s==0 and v['transfer']==0


def test_barrier():
    _,g=r.contributions([((8,0),{}),((3,0),{}),((-1,0),{})])
    assert r.statistics(g[0]['B'],0)[2]==0
    assert r.statistics(g[0]['L'],0)[2]==4
    a,b=r.contributions([(r.ZERO,{})]*17)
    assert all(v==[r.ZERO] for g in b for v in g.values())
