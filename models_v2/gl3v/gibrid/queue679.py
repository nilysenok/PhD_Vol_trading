"""K682. Previous-day loading innovation after a separate 22-day reference."""
import numpy as np
from .queue646 import (CHANNELS,MODES,MODELS,RULES,PAIRS,PARENTS,admissible,
    split,ready,sample,merged,prepare,apply,contrast,cosine,panel_data)
from .queue650 import pack19


def factors(raw):
    if np.isinf(raw).any() or raw.shape[1:]!=(17,51):
        raise ValueError('input')
    seen=np.isfinite(raw)
    r=np.where(seen,raw*1.e4,0.)
    ids=np.arange(17)
    donors=np.stack([ids[ids!=i] for i in ids])
    def side(ix):
        n=seen[:,ix].sum(2)
        return n>=4,r[:,ix].sum(2)/np.maximum(n,1)
    left,l=side(donors[:,::2])
    right,k=side(donors[:,1::2])
    have=seen&left&right
    have&=have.sum(-1,keepdims=True)>=2
    return tuple(np.ascontiguousarray(v) for v in (r,(l+k)*.5,l*k>0,have))


def avg(x,ok):
    return (x*ok).sum(-1)/np.maximum(ok.sum(-1),1)


def center(x,ok):
    return x-avg(x,ok)[...,None]


def variance(x,ok):
    return avg(center(x,ok)**2,ok)


def slope(x,y,ok):
    return avg(center(x,ok)*center(y,ok),ok)/variance(x,ok)


def rotate(e,ok):
    w=e.shape[1]
    ix=np.minimum.accumulate(np.where(ok,np.arange(w),w)[:,::-1],axis=1)[:,::-1]
    nxt=np.roll(ix,-1,axis=1)
    return np.take_along_axis(e,np.where(nxt==w,ix[:,:1],nxt),axis=1)


def estimate(r,f,J,ok):
    # Rows are distinct date/name requests with all 23 calendar positions.
    n=len(r)
    out=np.zeros((n,62))
    report=np.zeros((n,16))
    def flat(v):
        return np.ascontiguousarray(v[:,:22].reshape(n,22*51))
    a=flat(ok)
    b=ok[:,-1]
    mid=11*51
    valid=np.ones(n,dtype=bool)
    report[:,0]=ok[:,:22].any(-1).sum(-1)
    report[:,1]=a.sum(1)
    report[:,2]=b.sum(1)
    for v,m in ((flat(f),a),(flat(f)[:,:mid],a[:,:mid]),(flat(f)[:,mid:],a[:,mid:]),
                (flat(r),a),(f[:,-1],b)):
        valid&=variance(v,m)>1.e-12
    if not valid.any():
        return out,report
    a,b=a[valid],b[valid]
    def normalize(v):
        ref=flat(v)[valid]
        mu=avg(ref,a)
        sd=np.sqrt(variance(ref,a))
        return tuple((w-mu[:,None])/sd[:,None] for w in (ref,v[valid,-1]))
    x,t=normalize(f)
    y,u=normalize(r)
    beta=avg(x*y,a)
    beta1=slope(x[:,:mid],y[:,:mid],a[:,:mid])
    beta2=slope(x[:,mid:],y[:,mid:],a[:,mid:])
    report[valid,3:6]=np.column_stack([beta,beta1,beta2])
    report[valid,-1]=1.
    e=u-beta[:,None]*t
    later=rotate(e,b)
    E,C=avg(e*t,b),avg(e**2,b)
    def shapes(x,j):
        return (x*abs(x),abs(x),x*j)
    def verify(z,m):
        if (abs(avg(z,m))>1.e-9*(1.+avg(abs(z),m))).any():
            raise ArithmeticError('projection')
    for k,(g,q) in enumerate(zip(shapes(x,flat(J)[valid]),shapes(t,J[valid,-1]))):
        alpha=avg(g,a)
        gamma=avg(x*g,a)
        v=g-alpha[:,None]-gamma[:,None]*x
        verify(v,a)
        verify(x*v,a)
        z=q-alpha[:,None]-gamma[:,None]*t
        now=center(q,b)-slope(t,q,b)[:,None]*center(t,b)
        verify(now,b)
        verify(now*t,b)
        R,L,G,U=[avg(w,b) for w in (e*z,later*z,e*now,e*q)]
        terms=np.column_stack([R,-U,alpha*avg(e,b),gamma*E])
        if (abs(terms.sum(1))>1.e-9*(1+abs(terms).mean(1))).any():
            raise ArithmeticError('score')
        change=(abs(e*z-R[:,None])*b).max(1)/(b.sum(1)-1)
        report[valid,6+3*k:9+3*k]=np.column_stack([avg(z,b),avg(t*z,b),change])
        pos=26+12*k
        out[valid,pos:pos+6]=np.column_stack([R,L,E,G,U,C])
        out[valid,pos+6:pos+12]=1.
    if not np.isfinite(out).all() or not np.isfinite(report).all():
        raise ValueError('nonfinite')
    return out,report


def signals(axis,raw,names,days,cut,h):
    if (axis[1:]<=axis[:-1]).any() or cut>days[0]:
        raise ValueError('calendar')
    j=axis.searchsorted(days)-1
    aligned=np.full(len(j),np.datetime64('NaT','D'))
    aligned[j>=0]=axis[j[j>=0]]
    if np.any(aligned>=days):
        raise ValueError('time')
    out=np.zeros((len(j),17,62))
    info=np.zeros((len(j),17,16))
    ids=np.flatnonzero(j>=22)
    if ids.size:
        dates,reverse=np.unique(j[ids,None]+np.arange(-22,1),return_inverse=True)
        obs=factors(raw[dates])
        lookup=reverse.reshape(-1,23)
        for start in range(0,len(ids),16):
            orders=ids[start:start+16]
            ix=lookup[start:start+16]
            data=[np.ascontiguousarray(v[ix].transpose(0,2,1,3)).reshape(-1,23,51) for v in obs]
            a,b=estimate(*data)
            out[orders]=a.reshape(-1,17,62)
            info[orders]=b.reshape(-1,17,16)
    return out,aligned,info,None


def extract(axis,raw,names,days,cut,h):
    result=signals(axis,raw,names,days,cut,h)
    for n in (1,len(days)):
        stop=axis.searchsorted(days[n-1])
        old=signals(axis[:stop],raw[:stop],names,days[:n],cut,h)
        for actual,previous in zip(result[:3],old[:3]):
            np.testing.assert_array_equal(actual[:n],previous)
    return result


def describe(tag,block,names,days,axis,spans):
    fields='days train current beta beta1 beta2 zS xzS delS zV xzV delV zA xzA delA ready'.split()
    for s,record in zip(days,spans):
        for ticker,values in zip(names,record):
            yield dict(branch=tag,block=block,s=str(s),ticker=ticker,**dict(zip(fields,values)))
