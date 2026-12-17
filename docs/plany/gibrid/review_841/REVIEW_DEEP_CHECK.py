"""Independent richer-H/projection/moment comparisons. Manufactured arrays only."""
from copy import deepcopy
from fractions import Fraction
import numpy as np
from . import REVIEW_DEEP_REFERENCE as reference
from docs.plany.gibrid.deep_841 import rich_basis,projection,moments


def fixture():
    rng=np.random.default_rng(2841);days,m=80,9
    s=np.arange(np.datetime64('2015-01-01'),np.datetime64('2015-01-01')+days)
    coordinate=np.column_stack((3+rng.normal(0,.3,days),rng.normal(0,.1,days)))
    c=rng.normal(size=(days,4));mean=coordinate.mean(0);cm=c.mean(0);x=coordinate[:,0]-mean[0]
    k=reference.knots(x,[Fraction(1)]*days,2);b=reference.basis(x,k);bm=b.mean(0)
    q=reference.level(c-cm,b-bm);rows=np.repeat(np.arange(days),m);index=np.tile(np.arange(m),days)
    z=rng.normal(size=(days*m,3));private=np.zeros((days*m,3*m))
    for t,i in enumerate(index):private[t,3*i:3*i+3]=z[t]
    xa=np.column_stack((private,np.ones(len(rows)),(c-cm)[rows]));w=np.full(len(rows),1/17)
    xl=np.column_stack((xa,q[rows]));xs=np.column_stack((xl,(coordinate[:,1]-mean[1])[rows]))
    spectrum=np.linalg.svd(xs*np.sqrt(w)[:,None],compute_uv=False)
    current=coordinate[[5,25]];cc=(c-cm)[[5,25]]
    qb=reference.basis(current[:,0]-mean[0],k)-bm;ql=reference.level(cc,qb)
    common=np.ones((2,17),bool);joint=common.copy();joint[0,0]=False;common[1,16]=False
    query_z=np.zeros((2,17,3));query_z[:,9:]=np.nan;query_z[0,0]=np.nan
    return dict(policy=np.array('FULL'),active=np.arange(m),take=np.arange(len(rows)),
        train_s=s[rows],train_v=s[rows,None]+np.array([1,5,22]).astype('timedelta64[D]'),train_source_coordinates=coordinate[rows],train_source_c=c[rows],cut=np.datetime64('2016-01-01'),
        geometry_origins=s,geometry_means=mean,geometry_c_mean=cm,geometry_knots=k,geometry_knots_valid=np.array(True),
        geometry_origin_weight_num=np.array(['9']*days),geometry_origin_weight_den=np.array(['17']*days),
        geometry_weights=w,XA=xa,Xq=q[rows],tau=np.array(1e-12*spectrum[0]),full_spectrum=spectrum,
        query_LJ=np.ones((2,17)),query_source_coordinates=current,query_C=cc,query_level=ql,query_z=query_z,
        query_common_ready=common,query_joint_ready=joint)


def check():
    a=fixture();fit=projection.fit(a)
    assert fit['status']=='AVAILABLE' and fit['issued_L_is_fitted'] is True
    assert fit['nominal_H_columns']==30 and fit['residual_rank']==15 and not fit['admission_gate']
    x=a['train_source_coordinates'][:,0]-a['geometry_means'][0]
    k=reference.knots(x,[Fraction(1)]*len(x),5)
    np.testing.assert_array_equal(fit['knots'],k)
    basis=reference.basis(x,k);mean=basis.mean(0)
    h=reference.level(a['train_source_c']-a['geometry_c_mean'],basis-mean)
    xl=np.column_stack((a['XA'],a['Xq']))
    coef,residual=reference.project(xl,h,a['geometry_weights'],float(a['tau']))
    np.testing.assert_allclose(fit['coefficient'],coef,atol=1e-11,rtol=0)
    np.testing.assert_allclose(fit['training_residual'],residual,atol=1e-11,rtol=0)
    changed=deepcopy(a);changed['query_source_coordinates'][:]=999
    np.testing.assert_array_equal(projection.fit(changed)['coefficient'],fit['coefficient'])
    query,defined=projection.query(fit,a)
    assert not defined[0,0] and not defined[1,16] and defined[0,9:].all()
    assert np.isnan(query[~defined]).all() and np.isfinite(query[defined]).all()
    y=np.full((2,17),1.2);ok=np.ones(y.shape,bool);w=np.full(y.shape,1/34)
    out=moments.heldout(query,defined,y,np.ones_like(y),w,ok,fit['status'])
    expected=np.array([sum(w[defined]*query[defined,j]*(-.2)) for j in range(30)])
    np.testing.assert_allclose(out['moment'],expected,atol=1e-11,rtol=0)
    assert abs(out['coverage_weight']-32/34)<1e-14 and out['renormalized'] is False
    only=deepcopy(a);only['policy']=np.array('A_ONLY');other=projection.fit(only)
    assert other['status']=='AVAILABLE' and other['issued_L_is_fitted'] is False
    cold=deepcopy(a);cold['policy']=np.array('COLD_LJ');empty=projection.fit(cold)
    q,d=projection.query(empty,cold);assert not d.any() and np.isnan(q).all()
    no=moments.heldout(q,d,y,np.ones_like(y),w,ok,empty['status'])
    assert no['moment'] is None and no['coverage_weight']==0 and abs(no['unavailable_weight']-1)<1e-14
    tied=deepcopy(a);values=np.tile(np.arange(4),20).astype(float);rows=np.repeat(np.arange(80),9)
    tied['train_source_coordinates'][:,0]=values[rows]+3;tied['geometry_means'][0]=4.5
    tied['geometry_knots']=reference.knots(values-1.5,[Fraction(1)]*80,2)
    unavailable=projection.fit(tied)
    assert unavailable['status']=='UNAVAILABLE' and unavailable['reason']=='RICHER_TIED_KNOTS'
    print('PASS independent H30/K2nest/projection/originaltau/coverage/inactive/cold/A_ONLY/tied/futurequery; actual0')


if __name__=='__main__':check()
