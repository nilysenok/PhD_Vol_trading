import numpy as np


def input_grid():
    from test_s3_126 import tape
    g = tape(72)
    g['known'] = np.zeros_like(g['o'])
    g['h'] = g['o'].copy()
    g['k'] = g['right'].copy()
    return g


def compare(g):
    import s3credit,rules130,peer130
    books = {}
    for key,v in rules130.plan(g).items():
        np.testing.assert_array_equal(v,peer130.plan(g)[key])
        for delays in ((2,2),(1,1)):
            a,w = rules130.execute(g,key,delays,v)
            b,z = peer130.execute(g,key,delays,v)
            for name in a:
                np.testing.assert_array_equal(a[name],b[name])
            np.testing.assert_array_equal(w,z)
            books[key] = a
    return books


def test_cutoff():
    g = input_grid()
    g['known'][18,0] = 5
    g['known'][11,1] = 5
    g['c'][18,0] = g['c'][11,1] = 96
    g['k'][18:,0] = False
    a = compare(g)
    assert a['A']['used'][11,1]==0 and a['A']['used'][18,0]==5
    assert a['A']['orders'][11,1]==-1
    assert not a['B']['orders'][18,0] and a['G']['orders'][18,0]==-1
    g['k'][18:,0] = True
    a = compare(g)
    assert not a['A']['orders'][18,0] and a['H']['orders'][18,0]==-1
    g['known'][45:] = 10
    for key,z in compare(g).items():
        np.testing.assert_array_equal(z['orders'][:45],a[key]['orders'][:45])


def test_seller():
    g = input_grid()
    g['known'][18,:] = 5
    g['k'][:18,1:] = False
    g['k'][17,0] = False
    g['c'][21,1] = 101
    a = compare(g)
    assert a['A']['used'][18,0]==0 and a['A']['fills'][18,0]==-1
    assert a['C']['orders'][21,1]==1 and a['C']['orders'][27,2]==1
    assert not a['C']['orders'][18:21,1].any()
