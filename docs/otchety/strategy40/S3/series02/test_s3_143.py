import numpy as np


def panel():
    h = np.ones((30,17))*.7
    h[-1,:3] = [.98,.96,.9]
    h[9,4:6] = .99
    c = np.ones_like(h)*100
    c[-1,:4] = [95,90,90,110]
    k = np.zeros_like(h,bool)
    k[10:,:2] = True
    k[15:,2] = True
    k[16:,3] = True
    return dict(hh=h,fresh=np.ones_like(k),k=k,c=c,month=np.arange(30)//10>0,
                previous={'B':np.isin(range(17),[3,4,5])})


def test_change():
    from s3rating import matched
    d = panel()
    z = matched(143,d)
    assert all(v[0] and v[1] for v in z.values())
    assert all(z[u][3] and not z[u][2] for u in 'ABC')
    assert z['H'].sum()==2
    d['c'][-1,2] = 111
    d['k'][15,2] = False
    assert all(matched(143,d)[u][2] for u in 'ABC')


def test_cash():
    from s3rating import matched
    d = panel()
    d['c'][-1,3] = 100
    d['k'][:,0] = True
    d['previous']['B'][3] = False
    z = matched(143,d)
    assert z['C'].sum()==z['A'].sum()==2 and z['B'][2]
