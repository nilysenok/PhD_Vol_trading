import numpy as np


def data():
    x = np.ones((100,17))*.7
    x[:11,:3] = 1.
    x[11:,4:7] = 1.
    x[50:,8:11] = 1.
    c = x*100
    c[6:11,4] = 60
    k = np.ones_like(x,bool)
    k[11:,0] = False
    return dict(c=c,k=k,passed=np.ones_like(k),hh=x,fresh=np.ones_like(k),row=np.arange(100)>=10,
                week=np.arange(100)//5,month=np.arange(100)//20)


def test_seats():
    from dated148 import schedule
    d = data()
    y,v = schedule(148,d)
    assert y['B'][12,4] and y['C'][12,4] and v['C'][12]
    assert y['A'][16,1] and y['A'][16,4]
    assert y['Q'][19,1] and not y['Q'][20,1]
    d['fresh'][10,4] = False
    assert schedule(148,d)[1]['C'][12]
    d['c'][11,7] = 150
    assert not schedule(148,d)[1]['C'][12]


def test_daily():
    from dated148 import schedule,clock
    import author70,peer70
    d = data()
    rng = np.random.default_rng(148)
    d['k'] = rng.random(d['k'].shape)>.1
    d['c'] += rng.normal(size=d['c'].shape)
    z,_ = schedule(148,d)
    p,_ = schedule(148,{k:v[:56] for k,v in d.items()})
    for key,u in z.items():
        np.testing.assert_array_equal(u[:56],p[key])
        seats = u.repeat(9,axis=0)
        q = d['k'].repeat(9,axis=0)
        args = (np.ones_like(q,float),q,seats,clock(seats),2,1)
        a,b = author70.execute(*args),peer70.execute(*args)
        for k in a:
            np.testing.assert_array_equal(a[k],b[k])
