import numpy as np
import pandas as pd
import pytest
import geometry as g


def example():
    return pd.DataFrame(dict(ticker=['A','A','B'],
               date=pd.to_datetime(['2019-01-01','2019-06-01','2019-01-01']),
               tp=pd.to_datetime(['2019-01-02','2019-06-02','2019-01-02']),
               rv=[.5,2.,4.],state=[0,1,1],H152_P22=1.))


def test_unequal():
    p=example()
    w=g.weights(p)
    np.testing.assert_array_equal(w,[.25,.25,.5])
    x=np.array([[0,1,1],[0,2,1],[1,1,1.]])
    y,z,c=g.design(x,w)
    assert c.tolist()==[False,False,True]
    np.testing.assert_allclose(g.gram(y),[[.25,-.125,0],[-.125,.1875,0],[0,0,0]])
    np.testing.assert_allclose(g.gram(z),[[1,-1/np.sqrt(3)],[-1/np.sqrt(3),1]])


def test_one_day():
    y,z,c=g.design(np.zeros((1,2)),np.ones(1))
    assert np.all(c)
    assert g.spectral(y)[1]==(0.,0.,0)
    assert g.spectral(z)[1]==(0.,0.,0)
    assert np.isnan(g.transfer(np.eye(2),y))


def test_repeated():
    e,r,v=g.spectral(np.eye(4),True)
    np.testing.assert_allclose(e,1.)
    np.testing.assert_allclose(r,[4,4,4])
    _,(_,_,k),v=g.spectral(np.diag(np.r_[np.sqrt(18.),1.,1.,1.]),True)
    assert k==2 and v.shape==(4,4)
    np.testing.assert_allclose(g.transfer(v,np.eye(4)),1.)


def test_chain():
    x=np.array([[0.,0.,.75e-10,1.5e-10],[0.,0.,0.,0.]])
    groups,pairs=g.equiv(np.exp(x),x)
    assert len(groups)==3 and pairs=={(0,1),(0,2),(1,2),(2,3)}
    assert g.clusters(np.array([[1,.96,.90],[.96,1,.96],[.90,.96,1]]))==[(0,1,2)]


def test_outcome():
    p=example()
    F=np.array([[1,.5,1.],[1,1.,3.],[1,1.,2.]])
    g.validate(p,F)
    D,b,j,h,jr,dr,fr=g.losses(p,F,np.array([0,0,1]))
    assert h[0]==h[1]==0 and h[2]==pytest.approx(1-np.log(2))
    assert j[1]>h[1]
    a,r,c=g.family_stats(jr,dr,g.weights(p))
    assert a[0,1]>0 and not c.any()
    np.testing.assert_array_equal(np.diag(a),0.)


def test_reject():
    p=example()
    for q in [p.assign(rv=np.nan),p.assign(state=8),p.assign(date=p.tp),p.iloc[[0,0,1]]]:
        with pytest.raises(AssertionError):
            g.validate(q,np.ones((3,1)))
    for f in [np.ones((2,1)),np.zeros((3,1)),np.full((3,1),np.inf)]:
        with pytest.raises(AssertionError):
            g.validate(p,f)


def test_transfer():
    v=g.spectral(np.diag([4.,1.]),True)[2]
    assert g.transfer(v,np.diag([2.,3.]))==pytest.approx(4/13)


def test_slices():
    from audit import slices
    p=example()
    f=np.array([[1.,.51],[1.,1.],[1.,2.]])
    D,b,j,h,jr,dr,fr=g.losses(p,f,np.array([0,1]))
    groups,fams,rho=slices(p,f,b,j,h,dr,fr,np.arange(2),g.weights(p))
    assert np.isnan(rho)
    assert len(fams)==32
    assert all(np.isnan(x[-1]) for x in fams)
    for axis in ['half','cross','side','state','shock']:
        rows=[x for x in groups if x[0]==axis]
        assert sum(x[4] for x in rows)==1.
        assert np.nansum([x[5] for x in rows])==pytest.approx(g.weights(p)@b)


def test_spectrum_contract(monkeypatch):
    import audit
    keys=['period','subset','matrix','kind']
    vals=['H1','all','X','C']
    frames={'rank':pd.DataFrame([vals+[3,5.,np.exp(g.special.entr([.8,.2]).sum()),25/17,2,2]],
                                 columns=keys+['p','trace','entropy','participation','k90','space']),
            'spectrum':pd.DataFrame([vals+[1,4.],vals+[2,1.],vals+[3,0.]],columns=keys+['k','value'])}
    monkeypatch.setattr(audit,'csv',frames.__getitem__)
    basis=np.eye(3)[:,[1,0]]
    basis[:,0]*=-1
    audit.check_spectrum(tuple(vals[:3]),'C',np.diag([2.,1.,0.]),basis,True)
    with pytest.raises(AssertionError):
        audit.check_spectrum(tuple(vals[:3]),'C',np.diag([2.,1.,0.]),np.eye(3)[:,[1,2]],True)
