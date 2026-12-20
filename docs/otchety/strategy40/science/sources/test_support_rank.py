"""Only invented designs. The small direct projector is a test oracle."""
from datetime import date
import numpy as np
import pytest
import support_rank as sr


def fixture():
    x=np.arange(12,dtype=float)
    return (np.column_stack((x,x**2,np.ones(12))),np.column_stack((x**2,x**3)),
            np.ones(12,dtype=bool),[date(2018,1,1+i//3) for i in range(12)])


def test_comparison():
    values=dict(sr.examples())
    for data in values.values():
        q=data['Q']
        assert (q['rows'],q['columns'],q['groups'])==(316,405,158)
        assert q['constant_by_group']==[True]
    for key,rank,n in [('general',316,0),('shared',158,0),('duplicates',10,1)]:
        row=values[key]['Q']
        assert row['rank']==rank and row['retained_columns']==n
        assert row['remaining']==316-rank
        if n==0:
            assert row['fraction_left'][0]<1.e-19 and row['trace']<1.e-9
        else:
            assert row['fraction_left'][0]>.97 and row['trace']>152


def test_trace_direct():
    x,z,m,g=fixture()
    q=sr.audit(x,z,m,g)
    d=np.column_stack((x[:,:2],np.ones(12)))
    proj=np.einsum('ij,jk->ik',d,np.linalg.pinv(d))
    b=np.repeat(np.eye(4),3,axis=0)/np.sqrt(3.)
    left=np.einsum('ij,jk->ik',np.eye(12)-proj,b)
    assert q['X']['trace']==pytest.approx((left**2).sum(),abs=1e-10)
    assert q['X']['constant_by_group']==[False,False]
    assert q['X']['retained_columns']==1
    assert q['Q']['retained_columns']==0


def test_group_and_security():
    g=[date(2018,1,1+i//2) for i in range(12)]
    x=np.column_stack((np.repeat(np.eye(6),2,axis=0),np.ones(12)))
    z=np.column_stack((np.arange(12)//2,np.arange(12)%2))
    q=sr.audit(x,z,np.ones(12,bool),g)['X']
    assert q['remaining']==6 and q['dimension_bound']==5
    assert q['trace']<1.e-10 and q['constant_by_group']==[True,False]
    assert q['fraction_left']==pytest.approx([0.,1.],abs=1.e-10)
    assert q['retained_columns']==1


def test_missing():
    x,z,m,g=fixture()
    m[1::2]=False
    z[~m]=0
    x[:,-1]=m
    z[m,0]=1.
    g[1::2]=[None]*6
    q=sr.audit(x,z,m,g)['Q']
    assert q['rows']==6 and q['groups']==4 and q['fraction_left'][0] is None


def test_constant():
    n=3
    q=sr.audit(np.ones((n,1)),np.ones((n,2)),np.ones(n,bool),
               [date(2018,1,1)]*n)['Q']
    assert (q['rank'],q['retained_columns'],q['trace'])==(1,0,0.)


@pytest.mark.parametrize('bad',['source','mask','date','length','unobserved','empty','inf'])
def test_stop(bad):
    x,z,m,g=fixture()
    if bad=='source': x=x[:,:-1]
    if bad=='mask': m=m.astype(int)
    if bad=='date': g[-1]=None
    if bad=='length': g.pop()
    if bad=='unobserved': m[-1]=False
    if bad=='empty': m[:]=False
    if bad=='inf': z[5,0]=np.inf
    with pytest.raises(ValueError):
        sr.audit(x,z,m,g)
