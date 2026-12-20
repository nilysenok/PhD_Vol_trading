import numpy as np


def compare(g):
    import s3fraction,rules137,peer137
    d = {}
    for key,v in rules137.plan(g).items():
        np.testing.assert_array_equal(v,peer137.plan(g)[key])
        for delays in ((2,2),(1,1)):
            x,w = rules137.execute(g,key,delays,v)
            y,z = peer137.execute(g,key,delays,v)
            for k in x:
                np.testing.assert_array_equal(x[k],y[k])
            np.testing.assert_array_equal(w,z)
            d[key] = x
    return d


def test_gate():
    from test_s3_126 import tape
    g = tape(108)
    g['k'] = g['right'].copy()
    g['k'][17:20,0] = g['k'][35:40,0] = False
    g['h'] = g['c']+.1
    g['c'][49,0] += 1
    d = compare(g)
    assert not d['A']['held'][43,0] and d['A']['held'][51,0]
    assert d['C']['held'][51,0] and not d['H']['held'][51,0]


def test_exchange():
    from test_s3_126 import tape
    g = tape(108)
    g['right'][27:54,0] = False
    g['right'][27:54,3] = True
    g['k'] = g['right'].copy()
    g['h'] = g['c']+.1
    g['c'][56,0] += 2
    d = compare(g)
    assert d['B']['events'][:,2].sum()==1
    assert not d['B']['held'][57,0] and d['B']['held'][58,0]
    assert not d['G']['held'][58,0]
    e = compare({k:v[:56] for k,v in g.items()})
    for key in d:
        np.testing.assert_array_equal(d[key]['held'][:56],e[key]['held'])


def test_repeated():
    from test_s3_116 import tape
    g,_ = tape(140)
    g['h'] = g['c']+.01
    g['k'] = np.random.default_rng(137).random(g['k'].shape)>.2
    g['right'][360:900] = g['right'][359]
    compare(g)
