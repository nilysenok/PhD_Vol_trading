import numpy as np
from contextlib import nullcontext
import livecheck3 as l
import single181 as study


def run(d,core,key,lag=(1,1)):
    g = l.data(d)
    sim = study.compare(181,d,g,core,key,lag)
    team = sim['team'].repeat(9,axis=0)
    with study.restrict(108) if key=='B' else nullcontext():
        for mod in (l.author70,l.peer70):
            x = mod.execute(g['o'],g['k'],team,l.dated148.clock(team),*lag)
            for k,v in x.items():
                if k in sim:
                    np.testing.assert_array_equal(sim[k],v)
    return sim


def test_future():
    d = l.market()
    r,m = l.dated148.schedule(148,d)
    core = r['C'],m['C']
    t = 61
    clip = {k:v[:t+1].copy() for k,v in d.items()}
    for k in ('hour_c','hour_o','c','hh'):
        clip[k][t] = np.nan
    clip['hour_k'][t] = clip['hour_k'][t-1,8]
    clip['fresh'][t] = clip['passed'][t] = False
    for key in 'ABCDEF':
        for lag in ((1,1),(2,1),(1,2),(2,2)) if key in 'ABC' else ((1,1),):
            sim = run(d,core,key,lag)
            short = run(clip,tuple(v[:t+1] for v in core),key,lag)
            for k in ('team','event','reasons'):
                np.testing.assert_array_equal(sim[k][:t+1],short[k])


def switch():
    d = l.market()
    d['hour_k'][:] = d['k'][:] = d['fresh'][:] = d['passed'][:] = True
    d['hour_o'][:] = d['hour_c'][:] = d['c'][:] = 100
    d['hh'][:] = np.linspace(.90,.20,17)
    r = np.zeros_like(d['k'])
    r[12:15,0] = r[15:,1] = True
    m = np.arange(len(r))
    return d,(r,(m==12)|(m==15))


def test_keeper():
    d,m = switch()
    a = run(d,m,'A')
    assert a['reasons'][16,0] and a['team'][16,0]
    d['hour_k'][15,8,0] = d['k'][15,0] = False
    a = run(d,m,'A')
    assert not a['team'][16,0] and a['fills'][9*16,0]==-1


def test_one():
    d,m = switch()
    d['hour_c'][16,2,1] = d['hour_o'][16,2,1] = np.nan
    b = run(d,m,'B')
    assert b['orders'][:,1].sum()==1 and not b['fills'][:,1].any()
    assert run(d,m,'E')['fills'][:,1].sum()==1
    d['hour_k'][17,0,1] = False
    assert run(d,m,'B')['fills'][:,1].sum()==1


def test_return():
    d,m = switch()
    c = run(d,m,'C')
    assert c['reasons'][16,0]==3 and c['team'][16,0]
    d['c'][15,1] = 110
    assert run(d,m,'C')['reasons'][16,0]==4
    assert run(d,m,'F')['team'][16,0]
