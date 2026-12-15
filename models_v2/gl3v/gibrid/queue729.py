"""K732. Equal observed covariance, different links to the future."""
from fractions import Fraction
import numpy as np
from . import queue728 as prior
from .queue728 import replay,features,PARENTS,PHI

CHANNELS=dict(A='CA',D='CD',W='CW')
MODELS=list(CHANNELS.values())
PAIRS=[(r,k) for r in MODELS for k in ('XP','L1',*MODELS) if k!=r]
E=prior.E


def controls(s):
    return [*PARENTS,'L1',*(v for k,v in CHANNELS.items() if k!=s)]


def split(y,pred):
    remap=dict(zip(prior.CHANNELS.values(),MODELS))
    for row in prior.split(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in remap.items()})):
        row['signal']=remap[row['signal']]
        yield row


def loading(a,b,d):
    if (a<0).any() or (d<0).any():
        raise ValueError('negative prior')
    det=a*d-b*b
    for i in zip(*np.where(abs(det)<=1.e-13*np.maximum(a*d,b*b))):
        exact=Fraction(float(a[i]))*Fraction(float(d[i]))-Fraction(float(b[i]))**2
        if exact<0:
            raise ValueError('negative determinant')
        det[i]=float(exact)
    if (det<0).any() or not np.isfinite(det).all():
        raise ValueError('prior')
    den=np.maximum(a,d)
    return np.sqrt(np.minimum(np.divide(det,den,out=np.zeros_like(det),where=den>0),E))


def shared(d,valid,V,C,lam,p):
    load=np.where(valid,lam,0.)
    S=V+E
    n=S-load**2
    tau=n/S
    if (n<E-1.e-12).any() or (tau<.5-1.e-12).any():
        raise ValueError('normalizer')
    m=d.shape[1]
    donors=(d[:,:,None]==d[:,None,:])&(~np.eye(m,dtype=bool))&(load[:,None,:]!=0)
    H=np.sum(donors*(load**2/n)[:,None,:],axis=2)
    P=H/(1+tau*H)
    b={k:load*(coef-C/S) for k,coef in zip(MODELS,[1.,p,0.])}
    return load,S,n,tau,donors,H,P,b


def support(key,h,names,start,feat,parts):
    d=feat[0]
    lam,_,_,_,donors,_,P,b=parts
    number=donors.sum(2)
    for k in MODELS:
        active=(abs(b[k])*np.sqrt(P)>1.e-10)&(number>0)&(lam>0)
        pool=len(np.unique(d[active]))
        for i,name in enumerate(names):
            ok=active[:,i]
            t=d[ok,i]
            a=number[ok,i]
            yield dict(**key,h=h,rule=k,ticker=name,requests=len(d),active=len(t),
                dates=len(np.unique(t)),pool=pool,before=(t<start).sum(),
                minimum=a.min() if len(a) else None,maximum=a.max() if len(a) else None)


def effects(parts,r,p):
    lam,S,n,tau,donors,H,P,b=parts
    mu=lam*r/S
    Z=np.sum(donors*(lam*r/n)[:,None,:],axis=2)
    x=(Z-H*mu)/(1+tau*H)
    steps={k:t*x-.5*t*t*P for k,t in b.items()}
    implied=p*steps['CA']+(1-p)*steps['CW']+.5*p*(1-p)*lam**2*P
    np.testing.assert_allclose(steps['CD'],implied,atol=1.e-13,rtol=1.e-12)
    return steps


def prices(key,names,raw,feat,parts,h,xp):
    _,v,_,_,_,x,w,A,B,D=raw
    d,_,valid,r,V,C=feat
    p=PHI**(h+1)
    lf=x+p*w+.5*(A+2*p*B+p*p*(D-v))
    single=np.where(valid,np.exp(lf+C*(r+E/2-C/2)/(V+E)),xp)
    lam,_,_,_,_,_,P,b=parts
    steps=effects(parts,r+E/2,p)
    pred={k:single*np.exp(step) for k,step in steps.items()}
    for value in [single,*pred.values()]:
        if not (np.isfinite(value)&(value>0)).all():
            raise ArithmeticError('price')
    rows=[]
    for k,t in b.items():
        strength=t*t*P/2
        for i,name in enumerate(names):
            ok=(abs(t[:,i])*np.sqrt(P[:,i])>1.e-10)
            row=dict(**key,h=h,rule=k,ticker=name,n=ok.sum())
            if ok.any():
                z=steps[k][ok,i]
                row.update(lam2=(lam[ok,i]**2).mean(),P=P[ok,i].mean(),gain=strength[ok,i].mean(),
                           move=abs(z).mean(),maximum=abs(z).max(),up=(z>0).sum())
                for w0,u in b.items():
                    a,c,pp=t[ok,i],u[ok,i],P[ok,i]
                    loss=np.expm1(c*(c-a)*pp)+.5*(a*a-c*c)*pp
                    if loss.min() < -1.e-13:
                        raise ArithmeticError('negative regret')
                    row[w0]=loss.mean()
            rows.append(row)
    return single,pred,rows
