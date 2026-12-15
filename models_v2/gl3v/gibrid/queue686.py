"""К689. Movement of risk mass and personal market exposure."""
import numpy as np
from .queue683 import (prior,personal,integrate,estimate,panel_data,CHANNELS,MODES,
    MODELS,RULES,PAIRS,PARENTS,admissible,BREAK,split,ready,sample,merged,prepare,
    apply,contrast,cosine,pack19)


def states(p,m):
    overlap=1.-abs(p-m).sum(-1)
    left=m.cumsum(-1)-m
    right=m[...,::-1].cumsum(-1)[...,::-1]-m
    lead=(p*(right-left)).sum(-1)
    a,b=(p*p).sum(-1),(m*m).sum(-1)
    ratio=(a-b)/(a+b)
    y=np.stack([overlap,lead,ratio],axis=-1)
    if np.nanmax(abs(y),initial=0.)>1.+1.e-12:
        raise ArithmeticError('state')
    return y


def phases(q):
    out=np.full((len(q)+1,17,3),np.nan)
    if len(q)<22:
        return out
    window=np.lib.stride_tricks.sliding_window_view(q,22,axis=0).copy(order='C')
    profiles=window/window.sum(2,keepdims=True)
    for i in range(17):
        donors=profiles[:,np.arange(17)!=i,:].copy(order='C')
        n=np.isfinite(donors[:,:,0]).sum(1)
        m=np.nansum(donors,axis=1)/np.maximum(n,1)[:,None]
        m[n<8]=np.nan
        out[22:,i]=states(profiles[:,i],m)
    return out


def augment(d,g,mean,center,r):
    a=d-mean
    parts=[d,r[:,None]*a]
    for j in range(3):
        v=g[:,j:j+1]
        parts += [v,(v-center[j])*a]
    return np.column_stack(parts)


DESIGNS=tuple(([0,1,2]+list(range(j,j+size)))
              for j in (6,10,14) for size in (4,1))


def coefficients(rows,enhanced):
    return [estimate(enhanced,c,True) for c in DESIGNS]+[
        estimate(rows,[0,1,2],True),estimate(enhanced,list(range(6)),True)]


def values(x,z,g,history,expanded,coefs,i):
    previous,d,y=history
    mu,tau,fixed=integrate(previous,d,x)
    mean=d.mean(0)
    ex=expanded.mean(0)
    center=ex[[6,10,14]]
    now=np.column_stack([mu,tau,z])
    alt=np.column_stack([mu,fixed,z])
    feature=augment(now,g,mean,center,np.ones(len(x)))-ex
    without=augment(alt,g,mean,center,np.ones(len(x)))-ex
    def impact(f,b):
        return (f*b).sum(1)/y.mean()
    C=impact(now-mean,coefs[6][1][i])
    E=impact(feature[:,:6],coefs[7][1][i])
    answer=np.empty((len(x),3,6))
    for k,j in enumerate((0,2,4)):
        cols=DESIGNS[j]
        common,slopes=coefs[j]
        b=slopes[i]
        R=impact(feature[:,cols],b)
        G=impact(feature[:,cols],common)
        U=impact(without[:,cols],b)
        L=impact(feature[:,DESIGNS[j+1]],coefs[j+1][1][i])
        load=b[1]+(g[:,k]-center[k])*b[5]
        np.testing.assert_allclose(R-U,load*(tau-fixed)/y.mean(),rtol=0.,atol=1.e-9)
        answer[:,k]=np.column_stack([R,L,E,G,U,C])
    return answer


def raw_features(q,has,start,ask,h):
    if start>ask[0] or ask[-1]>len(q):
        raise ValueError('cut')
    x,a=prior.states(q)
    d,z=personal(q)
    m,v=prior.outcomes(q[:start],has[:start],a[:start],h)
    p=phases(q)
    enhanced=[]
    rows=[]
    records=[]
    ok=True
    for i in range(17):
        t=np.flatnonzero(np.isfinite(m[:,i])&np.isfinite(d[:start,i]))
        end=v[t,i]
        if (end<=t).any() or (end>=start).any():
            raise ValueError('maturity')
        t=t[np.isfinite(q[end,i])]
        Y=q[v[t,i],i]/d[t,i]
        xt=x[t,i]
        market=m[t,i]
        data=np.column_stack((market,np.maximum(market-1.,0.),z[t,i]))
        n=len(t)
        high=int((market>1.).sum())
        ok &= n>=22 and 0<high<n and np.ptp(xt,axis=0).min()>1.e-12 and np.ptp(z[t,i])>1.e-12
        rows.append((xt,data,Y))
        r=2.*np.arange(n)/max(n-1,1)-1.
        g=p[t,i]
        ok &= n>0 and np.isfinite(g).all() and np.ptp(g,axis=0).min()>1.e-12
        if n:
            plus=augment(data,g,data.mean(0),g.mean(0),r)
            enhanced.append((xt,plus,Y))
        rec=dict(n=n,ready=0)
        for k,name in enumerate(CHANNELS):
            for key,fn in zip(['mean','min','max'],[np.mean,np.min,np.max]):
                rec[name+key]=fn(g[:,k]) if n else 0.
            for key in ('M','W','z','direct'):
                rec[name+key]=0.
        records.append(rec)
    out=np.zeros((len(ask),17,62))
    if not ok:
        return out,records,0
    fits=coefficients(rows,enhanced)
    for i,r in enumerate(records):
        for k,name in enumerate(CHANNELS):
            b=fits[2*k][1][i]
            r.update({name+key:a for key,a in zip(['M','W','z','direct'],[*b[4:],b[3]])})
        use=np.isfinite(z[ask,i])&np.isfinite(x[ask,i,0])
        r['ready']=int(use.sum())
        result=values(x[ask[use],i],z[ask[use],i],p[ask[use],i],rows[i],enhanced[i][1],fits,i)
        for k in range(3):
            offset=26+k*12
            out[use,i,offset:offset+6]=result[:,k]
            out[use,i,offset+6:offset+12]=1.
    if not np.isfinite(out).all() or not all(np.isfinite(list(r.values())).all() for r in records):
        raise ValueError('nonfinite')
    return out,records,1


def extract(axis,raw,names,days,cut,h):
    start=axis.searchsorted(cut)
    ask=axis.searchsorted(days)
    if start<1 or days[0]<cut or not np.array_equal(axis[ask],days):
        raise ValueError('time')
    q,has=raw
    stop=ask[-1]
    result,records,ok=raw_features(q[:stop],has[:stop],start,ask,h)
    for loc in (0,-1):
        a=ask[loc]
        old,earlier,flag=raw_features(q[:a].copy(),has[:a].copy(),start,np.array([a]),h)
        np.testing.assert_array_equal(result[loc],old[0])
        for r1,r2 in zip(records,earlier):
            for key in r1:
                if key!='ready' and r1[key]!=r2[key]:
                    raise ArithmeticError('prefix')
        assert flag==ok
    return result,axis[ask-1],records,ok


def describe(tag,block,h,names,records):
    return [dict(branch=tag,block=block,h=h,ticker=t,**r) for t,r in zip(names,records)]
