import numpy as np


def tape():
    from test_s3_138 import data
    d = data()
    d['month'] = np.arange(8)//4
    d['right'] = np.zeros_like(d['k'])
    d['right'][:,0] = True
    d['right'][4:,1] = True
    d['right'][4:,3] = True
    d['c'][6:,0] += 1
    d['c'][6:,3] += 5
    return d


def test_leave_out():
    from s3rating import matched
    d = tape()
    z = matched(139,d)
    assert np.isnan(z['C'][0]) and z['C'][3]>0 and z['C'][1]<0
    assert np.isnan(z['G'][4]) and z['B'][4]==z['E'][4]
    assert np.isnan(z['A'][2]) and z['H'][0]!=z['F'][0]
    d['c'][6:,0] *= 1.1
    w = matched(139,d)
    assert w['A'][0]==z['A'][0] and w['A'][3]!=z['A'][3]


def test_fifth_unknown():
    from s3rating import matched
    d = tape()
    d['k'][:] = True
    d['k'][:3] = False
    z = matched(139,d)
    assert np.isnan(z['H']).all() and np.isnan(z['A']).all()
