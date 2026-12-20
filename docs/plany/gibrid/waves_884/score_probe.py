"""Finite-support synthetic derivative of a joint conditional-mean score. No data or fitting."""
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import (
    arrival, gradient, gradient_data, objective, sensitivities, synthetic, filter as state_filter
)


def mass_table(pi,origin):
    # For fixtures only. Four certain sessions per week force finite support.
    m=len(pi)
    if pi.shape!=(m,7) or np.any((pi<0)|(pi>1)) or not np.isfinite(pi).all():
        raise ValueError('calendar')
    if (np.sum(pi==1,axis=1)<4).any():
        raise ValueError('finite support proof required')
    count=np.zeros((m,22))
    count[:,0]=1.
    for step in range(1,43):
        prob=pi[:,(origin+step+3)%7,None]
        mass=count[:,[0,4,21]]*prob
        update=count*(1-prob)
        update[:,1:]+=count[:,:-1]*prob
        count=update
        yield step,mass
        if not count.any():
            return
    raise AssertionError('unresolved arrival probability')


def point_score(theta,c,batches,origin,pi,y):
    if not batches or batches[-1][0]>=origin or np.any(y<=0) or not np.isfinite(y).all():
        raise ValueError('clock or target')
    par,d=sensitivities.decode_with_derivatives(theta,c)
    fit=gradient.evaluate(theta,c,gradient_data.prepare(batches,len(c)),1.)
    initial=[fit[k] for k in ('mean','covariance','mean_gradient','covariance_gradient')]
    f=np.zeros_like(y,dtype=float)
    df=np.zeros((len(theta),)+y.shape)
    total=np.zeros_like(f)
    h=par.loading
    for step,mass in mass_table(pi,origin):
        if not mass.any():
            continue
        lag=origin+step-batches[-1][0]
        m,v,dm,dv=sensitivities.propagate(par,d,*initial,lag)
        e=np.einsum
        eta=par.alpha+e('ij,j->i',h,m)+.5*e('ij,jk,ik->i',h,v,h)
        de=(d['alpha']+e('pij,j->pi',d['H'],m)+e('ij,pj->pi',h,dm)+
            e('pij,jk,ik->pi',d['H'],v,h)+.5*e('ij,pjk,ik->pi',h,dv,h))
        part=np.exp(eta)[:,None]*mass
        total+=mass
        f+=part
        df+=de[:,:,None]*part[None,:,:]
    np.testing.assert_allclose(total,1.,atol=2e-14,rtol=0.)
    slope=np.mean((1-y/f)*df/f,axis=(1,2))
    return f,slope,fit['nll_gradient']


def other(theta,c,batches,origin,pi,y):
    r=objective.evaluate(theta,c,batches,1.)
    p=r['parameters']
    mean,cov=state_filter.posterior(p,r['state'])
    f=arrival.integrate(p,mean,cov,batches[-1][0],origin,pi,1e-14,1e-14,300)['forecasts']
    return f,np.mean(np.log(f/y)+y/f-1.)


def check(names):
    rng=np.random.default_rng(1134+names)
    theta,c=synthetic.fixture(names)
    # Condition the invented large-panel example, retaining correlated observation noise.
    theta[4*names+1:]*=.2
    theta[2*names:3*names+1]=np.linspace(.35,1.3,names+1)
    batches=[(k,[(i,'POSITIVE',float(rng.lognormal(c[i],.6)))
                 if (k+2*i)%7 else (i,'MISSING',None) for i in range(names)]) for k in (0,1,4,5,8)]
    pi=np.broadcast_to([1.,1.,1.,1.,.5,0.,0.],(names,7)).copy()
    pi[:,4]=np.linspace(.2,.8,names)
    y=rng.lognormal(c[:,None],.55,size=(names,3))
    f,slope,nll=point_score(theta,c,batches,9,pi,y)
    ref,_=other(theta,c,batches,9,pi,y)
    np.testing.assert_allclose(f,ref,rtol=1e-12,atol=0)
    # A clock error must fail. Changing a supervised target cannot change a forecast.
    with np.testing.assert_raises(ValueError):
        point_score(theta,c,batches,8,pi,y)
    with np.testing.assert_raises(ValueError):
        list(mass_table(pi*.9,9))
    np.testing.assert_array_equal(f,point_score(theta,c,batches,9,pi,y*3)[0])
    directions=np.eye(len(theta)) if names==3 else rng.standard_normal((10,len(theta)))
    worst=0.
    for u in directions:
        u=u/np.linalg.norm(u)
        step=1e-5
        plus=other(theta+step*u,c,batches,9,pi,y)[1]
        minus=other(theta-step*u,c,batches,9,pi,y)[1]
        worst=max(worst,abs((plus-minus)/(2*step)-np.dot(u,slope)))
    assert worst<2e-8
    cos=float(np.dot(slope,nll)/np.linalg.norm(slope)/np.linalg.norm(nll))
    print('SYNTHETIC',names,'names',len(theta),'parameters',len(directions),'directions',
          'max abs error %.3g cosine %.6f'%(worst,cos))


if __name__=='__main__':
    check(3)
    check(17)
