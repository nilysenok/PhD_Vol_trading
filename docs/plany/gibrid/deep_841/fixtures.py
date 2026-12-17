"""Invented matrices/quotes only; no scientific files or saved outcomes."""
from fractions import Fraction
import math
import numpy as np
from models_v2.gl3v.gibrid.options_basis841 import basis,level_block
from models_v2.gl3v.gibrid.options_geometry841 import exact_left_knots
from models_v2.gl3v.gibrid.options_predict841 import predict


def example(tied_rich=False):
    rng=np.random.default_rng(841);days,m=96,9;n=days*m
    origins=np.arange('2015-01-05','2015-04-11',dtype='datetime64[D]')
    ell=3.+rng.uniform(-.6,.6,days)
    if tied_rich:ell=np.repeat([2.4,2.8,3.2,3.6],24)
    r=rng.uniform(-.2,.3,days);coordinates=np.column_stack((ell,r))
    calendar=rng.uniform(-1,1,(days,4));mean=np.array([math.fsum(coordinates[:,j])/days for j in range(2)])
    cmean=np.array([math.fsum(calendar[:,j])/days for j in range(4)])
    fractions=[Fraction(m,17)]*days;x=ell-mean[0];k=exact_left_knots(x,fractions)
    b=basis(x,k);bm=np.array([math.fsum(b[:,j])/days for j in range(3)])
    common=calendar-cmean;level=level_block(common,b-bm)
    index=np.tile(np.arange(m),days);z=rng.normal(size=(n,3))
    a=np.zeros((n,3*m+5))
    for row,i in enumerate(index):a[row,3*i:3*i+3]=z[row]
    a[:,3*m]=1.;a[:,3*m+1:]=np.repeat(common,m,axis=0)
    q=np.repeat(level,m,axis=0);u=np.repeat(r-mean[1],m)
    weights=np.full(n,1./17);xs=np.column_stack((a,q,u))
    spectrum=np.linalg.svd(xs*np.sqrt(weights)[:,None],compute_uv=False)
    s=np.arange('2016-01-05','2016-01-11',dtype='datetime64[D]');T=len(s)
    qc=np.column_stack((np.linspace(2.1,3.9,T),np.linspace(-.15,.25,T)))
    cc=rng.uniform(-1,1,(T,4))-cmean;ql=level_block(cc,basis(qc[:,0]-mean[0],k)-bm)
    qu=qc[:,1]-mean[1];qz=rng.normal(size=(T,17,3));qz[:,m:]=np.nan
    common_ready=np.ones((T,17),bool);joint=common_ready.copy();joint[0,0]=False;qz[0,0]=np.nan
    known=np.ones(T,bool);known[2]=False;common_ready[2]=False;qc[2]=np.nan;cc[2]=np.nan;ql[2]=np.nan;qu[2]=np.nan
    dates=s-2;dates[1]=dates[0];dates[2]=np.datetime64('NaT','D')
    arrays=dict(tag=np.array('full'),block=np.array('2016'),h=np.array(1),cut=np.datetime64('2016-01-01'),
        end=np.datetime64('2016-12-31'),names=np.array([f'N{i}' for i in range(17)]),s=s,
        active=np.arange(m),policy=np.array('FULL'),take=np.arange(n),train_s=np.repeat(origins,m),
        train_v=np.column_stack([np.repeat(origins,m)+d for d in (1,5,22)]),
        train_source_coordinates=np.repeat(coordinates,m,axis=0),train_source_c=np.repeat(calendar,m,axis=0),
        XA=a,Xq=q,source_u=u,geometry_origins=origins,geometry_means=mean,geometry_c_mean=cmean,
        geometry_knots=k,geometry_knots_valid=np.array(True),geometry_weights=weights,
        geometry_origin_weight_num=np.array([str(v.numerator) for v in fractions]),
        geometry_origin_weight_den=np.array([str(v.denominator) for v in fractions]),
        full_spectrum=spectrum,tau=np.array(1e-12*spectrum[0]),query_LJ=np.ones((T,17)),query_z=qz,
        query_C=cc,query_level=ql,query_u=qu,query_common_ready=common_ready,query_joint_ready=joint,
        query_source_known=known,query_source_date=dates,query_source_coordinates=qc,
        query_source_ratio=np.array(['101/100','101/100','','102/100','103/100','104/100']),
        query_source_snapshot_versions=np.array(['VIX=v1;VIX3M=v2']*T))
    fitted=dict(policy='FULL',active=np.arange(m),parameters={})
    for j,(rule,width) in enumerate((('A',5),('L',20),('S',21))):
        private=np.zeros((17,3));private[:m]=rng.normal(0,.01,(m,3))
        shared=rng.normal(0,.025,width);shared[0]=.08+.01*j
        if rule=='S':shared[20]=.3
        fitted['parameters'][rule]=dict(private=private,shared=shared)
    issued=predict(fitted,arrays['query_LJ'],qz,cc,ql,qu,common_ready,joint)
    head={key:arrays[key] for key in ('tag','block','h','cut','end','names','s','query_LJ','active')}
    head.update(head_policy=np.array('FULL'),forecasts=issued['forecasts'],eta=issued['eta'],query_ready=issued['ready'])
    for rule,record in fitted['parameters'].items():
        head[rule+'_private']=record['private'];head[rule+'_shared']=record['shared']
    y=rng.uniform(.3,2.,(T,17));y[0,1]=np.nan;y[1,2]=0.
    v=np.broadcast_to(s[:,None]+1,y.shape).copy()
    return arrays,head,y,v
