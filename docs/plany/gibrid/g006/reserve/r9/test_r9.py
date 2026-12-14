import numpy as np
import pytest
import math
from model import search,matrix_index,blocks,choose_precise


def test_constant():
    L=np.full((3,4),.2)
    d,rows,c=search(L,[3])
    assert not rows and d['status']=='zero' and d['upper']==0
    assert (c['first']==0).all() and c['constant'][0]==0


def test_duplicate_grid():
    f=np.array([[4.,1.,1.,4.,4.],[1.,1.,1.,1.,1.]])
    assert np.array_equal(matrix_index(f,'grid'),[[1,1,1,0,0],[0]*5])
    assert np.array_equal(matrix_index(f,'rank'),[[1,2,0,3,4],[0,1,2,3,4]])
    assert not choose_precise(1.,4.,1.,4.,1,2)
    assert choose_precise(1.,4.,1.,np.nextafter(4.,0.),1,2)
    assert not choose_precise(1.,4.,1.,np.nextafter(4.,5.),1,2)


def test_decoders():
    f=np.array([[1.,2.,4.],[4.,1.,2.],[1.,4.,2.]])
    assert np.array_equal(matrix_index(f,'index'),np.tile(np.arange(3),(3,1)))
    for kind in ('grid','rank'):
        assert np.array_equal(np.take_along_axis(f,matrix_index(f,kind),axis=1),
                              np.sort(f,axis=1))
    tiny=np.array([[np.nextafter(1.,2.),1.,1.]])
    assert np.array_equal(matrix_index(tiny,'grid'),[[1,1,0]])


def test_infeasible():
    L=np.array([[1.,2.],[4.,1.]])
    d,_,_=search(L,[2])
    assert d['status']=='infeasible' and not np.isfinite(d['upper'])
    d,_,_=search(L,[2],1.)
    assert d['status']=='boundary_uncertain' and d['best_upper']==-1
    assert d['lower']==0 and abs(d['upper']-1)<1.e-8


def test_symmetric():
    L=np.array([[0.,1.],[1.,0.]])
    for D in (.1,.31):
        d,trace,c=search(L,[2],D)
        exact=1+D*math.log2(D)+(1-D)*math.log2(1-D)
        assert d['lower']<=exact<=d['upper'] and d['gap']<1.e-5
        for row in trace:
            assert row['lower']<=exact<=row['upper']
            assert row['max_lhs']<=1-1.e-10
    assert search(L,[1,1])[0]['status']=='zero'


def test_common_budget():
    L=np.array([[0.,1.,1.],[1.,0.,0.],[0.,.2,.2],[0.,.2,.2],[0.,.2,.2]])
    d,rows,c=search(L,[2,3],.1)
    exact=(1+.2*math.log2(.2)+.8*math.log2(.8))/2
    assert d['lower']<=exact<=d['upper'] and d['gap']<1.e-5
    prices=[]
    for r in rows:
        k=r['step']
        s=r['s']
        price=loss=0
        for i,part in enumerate(blocks([2,3])):
            scale=c['loga'][k,part]
            rhs=np.exp2(scale[:,None]-s*L[part]).mean(axis=0)
            assert rhs.max()<=1-1.e-10
            q=c['q'][k,i]
            p=q[None,:]*np.exp2(-s*L[part])
            p/=p.sum(1,keepdims=True)
            marginal=p.mean(axis=0)
            price+=np.mean((p*np.log2(p/marginal)).sum(axis=1))/2
            distortion=np.mean((p*L[part]).sum(axis=1))
            if k==d['best_upper'] and not i:
                assert distortion>.1
            loss+=distortion/2
        assert abs(price-r['info'])<1e-12 and abs(loss-r['loss'])<1e-12


def test_bad():
    with pytest.raises(ValueError):
        matrix_index(np.array([[np.nan]]),'grid')
    with pytest.raises(ValueError):
        search(np.array([[-1.,2.]]),[1])
