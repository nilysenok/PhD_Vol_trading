"""Score sensitivity beyond a finite personal-session horizon. Synthetic experiments only."""
import numpy as np
from models_v2.gl3v.gibrid.dynamic_joint_a import (
    gradient, gradient_data, sensitivities, synthetic, tail
)
from .score_probe import other


def expansion(p,d,m,v,dm,dv):
    eye=np.eye(len(m))
    H=p.loading
    S=p.stationary
    dH=d['H']
    ds=d['stationary']
    e=np.einsum
    a=p.alpha+.5*e('ij,j,ij->i',H,S,H)
    b=H*m
    gap=v-S[:,None]*eye
    C=.5*e('ij,ik,jk->ijk',H,H,gap)
    da=d['alpha']+e('pij,j,ij->pi',dH,S,H)+.5*e('ij,pj,ij->pi',H,ds,H)
    db=dH*m+H*dm[:,None,:]
    dg=dv-ds[:,:,None]*eye
    dc=.5*(e('pij,ik,jk->pijk',dH,H,gap)+e('ij,pik,jk->pijk',H,dH,gap)+
           e('ij,ik,pjk->pijk',H,H,dg))
    rho=abs(d['phi'])/(1-abs(p.phi))
    bound=abs(da)+(abs(db)+abs(b)*rho[:,None,:]).sum(2)
    bound+=(abs(dc)+abs(C)*(rho[:,None,:,None]+rho[:,None,None,:])).sum((2,3))
    return (a,b,C,da,db,dc),bound


def value(p,d,z,t):
    a,b,C,da,db,dc=z
    e=np.einsum
    u=p.phi**t
    du=t*p.phi**(t-1)*d['phi']
    eta=a+e('ij,j->i',b,u)+e('ijk,j,k->i',C,u,u)
    de=da+e('pij,j->pi',db,u)+e('ij,pj->pi',b,du)
    de+=e('pijk,j,k->pi',dc,u,u)+2*e('ijk,pj,k->pi',C,du,u)
    return eta,de


def probe():
    theta,c=synthetic.fixture(3)
    theta[6:10]=[1.4,-1.7,.0,.82]
    batches=[(k,[(0,'POSITIVE',.4+k/7),(1,'POSITIVE',.5),(2,'POSITIVE',1.3)]) for k in (0,3,7)]
    pi=np.broadcast_to([.9,.85,.7,.95,.8,.0,.02],(3,7)).copy()
    pi[1]*=.82
    pi[2]*=.91
    y=np.array([[.9,1,1.3],[1.7,1.,2.],[.3,.8,.6]])
    p,d=sensitivities.decode_with_derivatives(theta,c)
    fit=gradient.evaluate(theta,c,gradient_data.prepare(batches,3),1.)
    z,cap=expansion(p,d,fit['mean'],fit['covariance'],fit['mean_gradient'],fit['covariance_gradient'])
    upper=np.exp(tail.log_mean_sup(p,fit['mean'],fit['covariance']))
    mass=np.zeros((3,22))
    mass[:,0]=1.
    f=np.zeros((3,3))
    df=np.zeros((len(theta),3,3))
    saved=[]
    for step in range(1,151):
        prob=pi[:,(8+step+3)%7,None]
        point=prob*mass[:,[0,4,21]]
        new=mass*(1-prob)
        new[:,1:]+=prob*mass[:,:-1]
        mass=new
        eta,de=value(p,d,z,step+1)
        np.testing.assert_allclose(eta,tail.log_point_mean(p,fit['mean'],fit['covariance'],step+1),
                                   rtol=0,atol=2e-14)
        assert np.all(abs(de)<=cap+1e-14)
        part=point*np.exp(eta[:,None])
        f+=part
        df+=part*de[:,:,None]
        if step in (35,60,90,120,150):
            remainder=np.cumsum(mass,axis=1)[:,[0,4,21]]*upper[:,None]
            w=remainder/(f+remainder)
            err=cap[:,:,None]*w*(2*abs(1-y/f)+y/f)
            saved.append((step,(1-y/f)*df/f,err))
    for step,grad,err in saved[:-1]:
        assert np.all(abs(grad-saved[-1][1])<=err+saved[-1][2]+2e-13)
        print('DAYS',step,'upper bound %.5g'%err.max(),'difference %.5g'%abs(grad-saved[-1][1]).max())
    exact,_=other(theta,c,batches,8,pi,y)
    np.testing.assert_allclose(f,exact,rtol=1e-12,atol=1e-13)
    worst=0.
    for direction,slope in zip(np.eye(len(theta)),saved[-1][1].mean((1,2))):
        eps=1e-5
        plus=other(theta+direction*eps,c,batches,8,pi,y)[1]
        minus=other(theta-direction*eps,c,batches,8,pi,y)[1]
        worst=max(worst,abs(slope-(plus-minus)/(2*eps)))
    assert worst<2e-8
    print('PASS stochastic arrivals, 19 directions, max abs error %.3g'%worst)


if __name__=='__main__':
    probe()
