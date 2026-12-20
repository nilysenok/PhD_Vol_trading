import numpy as np


def compare(g):
    import s3book
    import rules113,peer113
    a,b = (m.plan(g) for m in (rules113,peer113))
    out = {}
    for key in a:
        np.testing.assert_array_equal(a[key],b[key],err_msg=key)
        for delays in ((2,1),(1,2),(1,1)):
            x,w = rules113.execute(g,key,delays,a[key])
            y,v = peer113.execute(g,key,delays,b[key])
            for name in x:
                np.testing.assert_array_equal(x[name],y[name])
            np.testing.assert_array_equal(w,v)
            out[key] = w
    return a,out


def test_repurchase():
    p = np.arange(144.)[:,None]+100
    k = (p<120)|((p>=136)&(p<150))|((p>=200)&(p<210))
    g = dict(o=p,h=p,l=p,c=p,k=k,right=p>0,month=np.arange(144)//72)
    x,w = compare(g)
    assert w['B'][2]==1 and w['B'][40]==.5 and w['D'][40]==1
    assert x['A'][60] and x['C'][120] and not x['C'][60]
    g['right'][24:32] = False
    assert compare(g)[1]['B'][40]==1


def test_missing():
    rng = np.random.default_rng(42)
    p = rng.random((540,6))+100
    p[rng.random(p.shape)<.025] = np.nan
    k = rng.random(p.shape)>.13
    for i in range(1,len(k)):
        k[i,np.isnan(p[i])] = k[i-1,np.isnan(p[i])]
    g = dict(o=p,h=p,l=p,c=p,k=k,month=np.arange(len(p))//90,
             right=np.repeat(rng.random((6,6))>.5,90,axis=0))
    compare(g)
