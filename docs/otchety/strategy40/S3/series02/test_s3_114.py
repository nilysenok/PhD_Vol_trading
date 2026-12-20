import numpy as np


def compare(g):
    import s3book
    import rules114,peer114
    result = {}
    for key in 'ABCH':
        for delays in ((1,2),(2,1),(1,1)):
            a,w = rules114.execute(g,key,delays,None)
            b,v = peer114.execute(g,key,delays,None)
            for name in ('held','orders','fills'):
                np.testing.assert_array_equal(a[name],b[name])
            np.testing.assert_array_equal(w,v)
            np.testing.assert_array_equal(w>0,a['held'])
            assert w.sum(1).max()<=3
            result[key] = w
    return result


def test_sales():
    p = np.arange(90.)[:,None]+np.zeros((90,2))+100
    k = (p<120)
    k[:30,1] = False
    k[30:,1] = True
    p[23:26,0] = 116
    p[40:,0] = 99
    right = np.ones_like(k)
    g = dict(o=p,h=p+1,l=p-1,c=p,k=k,right=right,month=np.arange(90)//45,div=p*0)
    out = compare(g)
    assert out['A'][22,0]==.5 and out['A'][42,0]==0
    assert out['B'][22,0]==1 and out['B'][25,0]==.5
    assert out['H'][25,0]==0
    assert out['C'][37,0]==.5 and out['C'][38,0]==0
    right[45:] = False
    assert not compare(g)['C'][45:].any()


def test_stress():
    rng = np.random.default_rng(42)
    p = rng.random((540,6))+100
    p[rng.random(p.shape)<.025] = np.nan
    k = rng.random(p.shape)>.13
    for i in range(1,len(k)):
        k[i,np.isnan(p[i])] = k[i-1,np.isnan(p[i])]
    g = dict(o=p,h=p,l=p,c=p,k=k,month=np.arange(len(p))//90,div=np.zeros_like(p),
             right=np.repeat(rng.random((6,6))>.5,90,axis=0))
    compare(g)
