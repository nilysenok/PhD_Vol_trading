"""Independent K596 geometry and QLIKE regression, built from card only."""
from fractions import Fraction as Q
from math import gcd,fsum
import numpy as np


def longest(stamps):
    stamps=np.asarray(stamps,dtype='datetime64[ns]');assert len(stamps) and (np.diff(stamps)>np.timedelta64(0,'ns')).all()
    breaks=np.r_[0,np.flatnonzero(np.diff(stamps)!=np.timedelta64(10,'m'))+1,len(stamps)]
    lengths=np.diff(breaks);which=int(np.argmax(lengths))
    return int(breaks[which]),int(breaks[which+1])


def common_int(prices,level):
    ratios=[float(x).as_integer_ratio() for x in [*prices,level]]
    assert all(n>0 for n,d in ratios)
    den=max(d for n,d in ratios);values=[n*(den//d) for n,d in ratios]
    return values[:-1],values[-1]


def measure_level(p,numerator,denominator=1):
    """H on p at rational level n/d in the common integer price units."""
    m=len(p)-1;assert m>=2 and numerator>0 and denominator>0
    diff=[v*denominator-numerator for v in p];sign=[(v>0)-(v<0) for v in diff]
    crossings=[j for j in range(1,m+1) if sign[j-1]*sign[j]<0];N=len(crossings)
    H1=Q(-sign[0]*sum(sign[1:-1]),m-1)
    H3=Q(sum(2*j-m-1 for j in crossings),(m-1)*max(1,N));H2=Q(0)
    for j in crossings:
        a,b=p[j-1],p[j];v1,v2=abs(diff[j-1]),abs(diff[j]);t1,t2=a*denominator+numerator,b*denominator+numerator
        a1,a2=v1*t2,v2*t1;H2+=Q(2*min(a1,a2),a1+a2)
    return (H1,H2/m,H3),Q(N,m),sign


def geometry(prices,previous):
    """Exact rational H(p),H(q) at L and p0²/L; one float conversion later."""
    p,L=common_int(prices,previous);m=len(p)-1;assert m>=2
    product=p[0]*p[-1];out=[];memo={}
    def at(n,d):
        g=gcd(n,d);key=n//g,d//g
        if key not in memo:memo[key]=measure_level(p,*key)
        return memo[key]
    for n,d in [(L,1),(p[0]*p[0],L)]:
        hp,np_,_=at(n,d);other,nq,sign=at(product*d,n)
        hq=(Q(-sign[-1]*sum(sign[1:-1]),m-1),other[1],-other[2])
        A=tuple((a+b)/2 for a,b in zip(hp,hq));C=tuple((a-b)/2 for a,b in zip(hp,hq))
        out.append(dict(A=A,C=C,Np=np_,Nq=nq,Hp=hp,Hq=hq))
    return out


def path_features(prices,previous):
    p=np.asarray(prices,float);assert len(p)>=3 and np.isfinite(p).all() and (p>0).all() and np.isfinite(previous) and previous>0
    m=len(p)-1;g=float(np.log(p[0]/previous));end=float(np.log(p[-1]/previous));r=np.log(p[1:]/p[:-1]);nonflat=np.flatnonzero(p[1:]!=p[:-1])+1
    clock=Q(sum(2*int(j)-m-1 for j in nonflat),(m-1)*max(1,len(nonflat)))
    raw=[g/(1+abs(g)),end/(1+abs(end)),r[0]/(1+abs(r[0])),float(p[0]==previous),float(Q(m,m+22)),float(Q(m-len(nonflat),m)),float(clock),g*g,float(np.sum(r*r)),abs(g*r[0])]
    exact=geometry(p,previous)
    for one in exact:raw.extend(float(v) for v in [one['Np'],one['Nq'],*one['A']])
    for one in exact:raw.extend(float(v) for v in one['C'])
    assert len(raw)==26
    return np.array(raw),exact


def design(raw,RVu,B,acceleration):
    raw=np.asarray(raw,float);assert raw.shape[-1]==26
    value=raw[...,:20].copy();value[...,7:10]/=np.asarray(RVu)[...,None]
    R=np.concatenate([np.ones(np.shape(B)+(1,)),((RVu-B)/(RVu+B))[...,None],np.asarray(acceleration)[...,None],value],axis=-1)
    T=np.concatenate([R,raw[...,[21,24]]],axis=-1);assert R.shape[-1]==23 and T.shape[-1]==25
    return R,T


def derivatives(beta,X,z):
    signal=np.einsum('ij,j->i',X,beta,optimize=False);level=z*np.exp(-signal)
    grad=np.einsum('ij,i->j',X,(1-level)/17,optimize=False)+22*beta
    H=np.einsum('ij,ik,i->jk',X,X,level/17,optimize=False)+22*np.eye(X.shape[1])
    return grad,H,signal,level


def solve(X,z):
    X=np.asarray(X,float);z=np.asarray(z,float);assert X.ndim==2 and len(X)==len(z) and np.isfinite(X).all() and np.isfinite(z).all() and (z>=0).all()
    beta=np.zeros(X.shape[1]);halves=0
    if not len(X):return beta,0.,0,0
    for iteration in range(120):
        grad,H,signal,level=derivatives(beta,X,z);norm=float(np.linalg.norm(grad))
        if norm<=1e-10:return beta,norm,iteration,halves
        step=np.linalg.solve(H,-grad);linear=float(grad@step);alpha=1.
        for trial in range(80):
            change=np.einsum('ij,j->i',X,alpha*step,optimize=False)
            with np.errstate(over='ignore',invalid='ignore'):
                terms=level*np.expm1(-change)+change
            penalty=22*alpha*float(beta@step)+11*alpha*alpha*float(step@step)
            delta=fsum(terms)/17+penalty if np.isfinite(terms).all() else np.inf
            if delta<=.1*alpha*linear:break
            alpha/=2;halves+=1
        else:raise ArithmeticError('Newton line search did not descend')
        beta+=alpha*step
    raise ArithmeticError('Newton gradient did not converge')


def metric(z,forecast):
    r=np.asarray(z)/np.asarray(forecast);return r-np.log(r)-1
