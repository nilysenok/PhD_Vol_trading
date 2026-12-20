from types import SimpleNamespace
import numpy as np


def tape(n=90):
    rng = np.random.default_rng(116)
    p = rng.random((n*9,17))+10
    k = rng.random(p.shape)>.04
    m = np.arange(n)//5
    rx = np.zeros_like(k)
    for i in range(len(p)):
        rx[i,(np.arange(3)+m[i//9])%17]=True
    g = dict(k=k,c=p,o=p.copy(),right=rx,month=np.repeat(m,9),div=p*.005)
    f = SimpleNamespace(ds=np.arange(n),reset=np.arange(n)%5==0,row=m>=1,
                        fresh=np.ones((n,17),bool),hh=rng.random((n,17)),close=p[8::9])
    g['right'][:45] = False
    return g,f


def features(g,f):
    import s3past
    import rules116,peer116
    a,b = (mod.measures(g,f) for mod in (rules116,peer116))
    for x,y in zip(a,b):
        np.testing.assert_array_equal(x,y)
    return a


def test_prefix():
    g,f = tape()
    stats = features(g,f)
    assert stats[1][:,:,:,3].max()>2
    g2 = {key:v[:45*9] for key,v in g.items()}
    f2 = SimpleNamespace(**{key:v[:45] for key,v in vars(f).items()})
    prefix = features(g2,f2)
    for x,y in zip(stats,prefix):
        np.testing.assert_array_equal(x[:45],y)


def test_open_and_closed():
    g,f = tape()
    g['k'][:] = True
    stats = features(g,f)
    assert not stats[1][10,:,:,3].any()
    assert stats[1][-5,:,:,3].max()>1
    g['o'][::53,2] = np.nan
    f.fresh[45:55,2] = False
    features(g,f)
