import numpy as np
from models_v2.gl3v.gibrid import queue797 as r


def test_distance():
    a=np.ones((2,17,23))*10
    a[0,:,0]=11
    a[1,:,0]=20
    assert (np.sign(a[:,:,:1]-a[:,:,1:])==1).all()
    z=r.fields(a)
    assert (z[0,:,0]<z[1,:,0]).all()
    np.testing.assert_array_equal(z,r.fields(a*2))
    assert not r.fields(a*0).any()


def test_dispersion():
    u=np.zeros((2,17,22))
    u[0,:2]=.5
    u[1,0]=.25
    u[1,1]=.75
    i,m,p,v=r.summarize(u,np.ones((2,17),bool))
    assert p[0,2]==p[1,2] and m[0,2]==m[1,2]
    assert v[1,2]-v[0,2]==2*.25**2/16
    np.testing.assert_array_equal((v+p)[:,2],(u**2).sum(1).mean(1)/16)


def test_donors():
    days=np.arange('2015-01-01','2015-05-01',dtype='datetime64[D]')
    rv=np.random.default_rng(797).random((len(days),17))
    rv[4,5]=np.nan
    s=days[:80]
    z=r.query(days,rv,s)
    assert not z[:23].any() and not z[23,5,:2].any()
    rv[79:]=1.e3
    for d,x in [(days,rv),(days[:79],rv[:79])]:
        np.testing.assert_array_equal(r.query(d,x,s),z)
    for j in range(17):
        e=rv.copy()
        e[:,j]=np.nan
        np.testing.assert_allclose(z[:,j,2:],r.query(days,e,s)[:,j,2:],atol=1.e-13)


def test_rotation():
    g=np.random.default_rng(797)
    z=g.normal(size=(17,40,13))
    z-=z.mean(1,keepdims=True)
    y=g.lognormal(size=(17,40))
    expanded=r.augment(z)
    np.testing.assert_allclose((z*z).sum(2),(expanded[:,:,r.SETS['E']]**2).sum(2),atol=1.e-13)
    for mode in r.PEN:
        v,e=[expanded[:,:,r.SETS[k]] for k in ('V','E')]
        x1,x2=[r.joint.predict(x,r.joint.solve(x,y,mode)[0]) for x in (v,e)]
        np.testing.assert_allclose(x1,x2,atol=1.e-11,rtol=0.)
