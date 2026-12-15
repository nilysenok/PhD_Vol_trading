"""K731. Exact one-observation tilts at a shared archive prior."""
from functools import lru_cache
import numpy as np
from scipy.special import log_ndtr, logsumexp, roots_hermitenorm, wrightomega, polygamma
from scipy.optimize import brentq
from . import state592 as old
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES

CHANNELS=dict(L='L1',M='M1',P='P1')
MODELS='L1 M1 P1 N1 E1 G1 M2 P2 Z0'.split()
PAIRS=[(r,k) for r in CHANNELS.values() for k in ('XP','E1','G1','Z0')]+[('M1','M2'),('P1','P2')]
PHI=old.PHI
ALPHA=(1+np.sqrt(13))/2
E=7/9
GAMMA=brentq(lambda x:polygamma(1,x)-E,1.,4.,xtol=1.e-14)


def controls(s):
    return [*PARENTS,'E1','G1','Z0',*dict(L=[],M=['L1'],P=['L1','N1'])[s]]


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    for row in reciprocal(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})):
        row['signal']=keys[row['signal']]
        yield row


def replay(panel,names,cut,days,param):
    if days[0]<cut or (days[1:]<=days[:-1]).any() or list(param.ticker)!=names:
        raise ValueError('calendar')
    q=param.qP.to_numpy()
    v=param.vP.to_numpy()
    start=param.start.to_numpy()
    initial=np.ones(len(names))
    count=np.zeros((len(days),len(names)),int)
    values=[]
    for i,name in enumerate(names):
        rows=panel[panel.ticker==name]
        stamps=rows.date.to_numpy('datetime64[D]')
        if (stamps[1:]<=stamps[:-1]).any():
            raise ValueError('order')
        upto=stamps.searchsorted(days)
        y=rows.rv.to_numpy(float)[:upto[-1]].copy()
        if (y<0).any() or not np.isfinite(y).all():
            raise ValueError('value')
        if name=='IRAO':
            y[stamps[:len(y)]==old.BREAK]=np.nan
        first=np.flatnonzero(y[:stamps.searchsorted(cut)]>0)[:22]
        if start[i]!=(first[-1]+1 if len(first)==22 else 0):
            raise ValueError('initial position')
        if start[i]:
            initial[i]=y[first].mean()
            count[:,i]=upto-start[i]
        values.append((stamps[start[i]:len(y)],y[start[i]:]))
    if (count<0).any():
        raise ValueError('count')
    n=count.max()
    d=np.full((max(1,n),len(names)),np.datetime64('NaT','D'))
    obs=np.full(d.shape,np.nan)
    for i in np.flatnonzero(start):
        d[:count[-1,i],i],obs[:count[-1,i],i]=values[i]
    path=np.zeros((n+1,5,len(names),1))
    path[0,0,:,0]=np.log(initial)-1/44
    path[0,2]=1/22
    path[0,4,:,0]=v
    for j in range(n):
        live=count[-1]>j
        path[j+1][:,live]=old.update(path[j][:,live],q[live,None],v[live,None],obs[j,live])
    i=np.arange(len(names))
    prev=np.maximum(count-1,0)
    stamp=np.where(count>0,d[prev,i],np.datetime64('NaT','D'))
    if (stamp>=days[:,None]).any():
        raise ValueError('future')
    state=path[count,:,i,0].transpose(2,0,1)
    l,z,ll,lz,zz=path[prev,:,i,0].transpose(2,0,1)
    return (state,v,start>0,stamp,np.where(count>0,obs[prev,i],np.nan),
            l-q/2,PHI*z,ll+q,PHI*lz,PHI**2*zz+(1-PHI**2)*v)


def features(raw,h,base):
    state,v,ready,d,y,x,w,A,B,D=raw
    xp=old.forecast(state,v,h)
    xp[:,~ready]=base['B'][:,~ready]
    np.testing.assert_allclose(xp,base['XP'],rtol=1.e-9,atol=1.e-12)
    p=PHI**(h+1)
    V=A+2*B+D
    C=A+B+p*(D+B)
    if (V<0).any() or ((V==0)&(abs(C)>1.e-14)).any():
        raise ArithmeticError('V')
    valid=(y>0)&np.isfinite(y)
    r=np.log(np.where(valid,y,1.))-(x+w-v/2)
    active=valid&(V>0)&(abs(C)>1.e-10)
    return d,active,valid,r,V,C


def laplace(r,V):
    a=ALPHA
    b=a-1
    s=np.sqrt(V)
    A=-a*r+.5*a*a*V+log_ndtr((r-a*V)/s)
    B=b*r+.5*b*b*V+log_ndtr((-r-b*V)/s)
    z=np.logaddexp(A,B)
    left,right=np.exp(A-z),np.exp(B-z)
    first=-a*left+b*right
    edge=np.exp(-.5*r*r/V-.5*np.log(2*np.pi*V)-z)
    second=a*a*left+b*b*right-(a+b)*edge-first**2
    return z,first,second


def rare(r,V,sign):
    pi=1/22
    delta=sign*np.log(2.)
    tau=E-pi*(1-pi)*delta**2
    u=r+np.log1p(pi*np.expm1(delta))+.5*tau
    den=V+tau
    a=np.log1p(-pi)-.5*u*u/den
    b=np.log(pi)-.5*(u-delta)**2/den
    z=np.logaddexp(a,b)
    post=np.exp(b-z)
    return z,(delta*post-u)/den,-1/den+post*(1-post)*(delta/den)**2,post


@lru_cache(None)
def nodes(n):
    x,w=roots_hermitenorm(n)
    return x,np.log(w)


def quadrature(r,V,C,k,n):
    t,weight=nodes(n)
    w=wrightomega(np.log(k*V)+r+k*V)
    mode=w-k*V
    u=np.sqrt(V/(1+w))[:,None]*t
    lw=weight+(w/V)[:,None]*(.5*u**2-u-np.expm1(-u))
    adj=(C/V)[:,None]*(mode[:,None]+u-.5*C[:,None])
    return logsumexp(lw+adj,axis=1)-logsumexp(lw,axis=1)


def ratios(r,V,C):
    m,dm,d2m=laplace(r,V)
    p,dp,d2p,post=rare(r,V,1)
    vals=dict(L1=C*(r+E/2-C/2)/(V+E),M1=laplace(r-C,V)[0]-m,
              P1=rare(r-C,V,1)[0]-p,N1=rare(r-C,V,-1)[0]-rare(r,V,-1)[0],
              M2=-C*dm+C*C*d2m/2,P2=-C*dp+C*C*d2p/2,Z0=np.zeros_like(r))
    for label,k in [('E1',1.),('G1',GAMMA)]:
        lo=quadrature(r,V,C,k,64)
        hi=quadrature(r,V,C,k,128)
        if (abs(lo-hi)>1.e-9).any():
            lo,hi=hi,quadrature(r,V,C,k,256)
        np.testing.assert_allclose(lo,hi,rtol=0.,atol=1.e-9)
        vals[label]=hi
    if (abs(vals['M1'])>ALPHA*abs(C)+1.e-12).any():
        raise ArithmeticError('M bound')
    return vals,post


def prices(raw,features,h,xp):
    _,v,_,_,_,x,w,A,B,D=raw
    _,active,valid,r,V,C=features
    p=PHI**(h+1)
    lf=x+p*w+.5*(A+2*p*B+p*p*(D-v))
    use=valid&(V>0)&(C!=0)
    rates={k:np.zeros_like(x) for k in MODELS}
    prob=np.full_like(x,np.nan)
    if use.any():
        results,prob[use]=ratios(r[use],V[use],C[use])
        for k,b in results.items():
            rates[k][use]=b
    pred={k:np.where(valid,np.exp(lf+z),xp) for k,z in rates.items()}
    for value in pred.values():
        if not (np.isfinite(value)&(value>0)).all():
            raise ArithmeticError('price')
    for j in range(len(v)):
        ok=active[:,j]
        if not np.isfinite(prob[ok,j]).all():
            raise ArithmeticError('missing')
    return pred,rates,prob
