"""K684. A forecast of the market on the recipient's future session."""
import numpy as np
import pandas as pd

CHANNELS="SVA"
COLS=["mu","tau","F","P","U","m0"]
BREAK=np.datetime64('2015-01-20')


def matrix(frame):
    wide=frame.pivot(index='date',columns='ticker',values='rv').sort_index().sort_index(axis=1)
    if wide.shape[1]!=17 or not np.isfinite(frame.rv).all():
        raise ValueError('input')
    axis=wide.index.to_numpy('datetime64[D]')
    names=list(wide)
    q=np.ascontiguousarray(np.rint(wide.to_numpy()*1.e12))
    has=np.isfinite(q)
    q[q<=0]=np.nan
    q[axis==BREAK,names.index('IRAO')]=np.nan
    return axis,names,q,has


def states(q):
    # Row t contains only the 22 rows strictly preceding t.
    a=np.full((len(q)+1,17,17),np.nan)
    x=np.full((len(q)+1,17,3),np.nan)
    if len(q)<22:
        return x,a
    z=np.lib.stride_tricks.sliding_window_view(q,22,axis=0)
    total=z.sum(-1)
    ok=np.isfinite(total)[:,None,:]&~np.eye(17,dtype=bool)
    n=ok.sum(2)
    a[22:]=np.where(ok,total[:,None,:]/22.,np.nan)
    r=np.where(ok,z[:,None,:,-1]/a[22:],0.)
    w=np.maximum(n,1)
    x[22:,:,0]=((22.*z[:,None,:,-1]>total[:,None,:])&ok).sum(2)/w
    t=r.sum(2)
    x[22:,:,1]=(r*r).sum(2)/np.where(t>0.,t*t,1.)
    x[22:,:,2]=np.where(ok,(z[:,:,-5:].sum(-1)/total)[:,None,:],0.).sum(2)/w
    x[22:][n<8]=np.nan
    if np.isinf(x).any() or ((x<0.)|(x>1.+1.e-12)).any():
        raise ArithmeticError('state')
    return x,a


def outcomes(q,has,norm,h):
    if h not in (1,5,22):
        raise ValueError('personal horizon')
    target=np.full(has.shape,-1,int)
    m=np.full(has.shape,np.nan)
    for i in range(17):
        ix=np.flatnonzero(has[:,i])
        s,v=ix[:-h],ix[h:]
        target[s,i]=v
        y=q[v]/norm[s,i]
        count=np.isfinite(y).sum(1)
        have=count>=8
        m[s[have],i]=np.nansum(y[have],axis=1)/count[have]
    if np.isinf(m).any() or (m<=0.).any():
        raise ArithmeticError('outcome')
    return m,target


def forecast(x,m,query):
    n=len(m)
    if len(x)!=n or not np.isfinite(m).all() or not np.isfinite(x).all():
        raise ValueError('unavailable')
    high=np.maximum(m-1.,0.)
    m0,u=(m.mean(),high.mean()) if n else (1.,0.)
    span=np.ptp(x) if n else 0.
    count=int((m>1.).sum())
    valid=n>=22 and 0<count<n and span>1.e-12
    active=np.isfinite(query)&valid
    y=np.tile([m0,u,u,max(m0-1.,0.),u,m0],(len(query),1))
    if active.any():
        w=1.-abs(query[active,None]-x)+22./n
        denom=w.sum(1)
        mu=(w*m).sum(1)/denom
        tau=(w*high).sum(1)/denom
        fixed=np.maximum(mu[:,None]*m/m0-1.,0.).mean(1)
        y[active,:4]=np.column_stack([mu,tau,fixed,np.maximum(mu-1.,0.)])
    margin=1.e-12*(1.+y[:,0:1])
    if (not np.isfinite(y).all() or (y<0.).any() or
        (y[:,1:3]<y[:,3:4]-margin).any() or (y[:,1:3]>y[:,:1]+margin).any()):
        raise ArithmeticError('Jensen')
    df,dp=(abs(y[active,1]-y[active,i]).max(initial=0.) for i in (2,3))
    return y,dict(n=n,low=n-count,high=count,span=span,ready=int(active.sum()),m0=m0,
                  t0=u,deltaF=df,deltaP=dp,valid=int(valid and df>1.e-12 and dp>1.e-12))


def fit(q,has,cut,h,requests):
    if not len(requests) or cut>requests.min() or requests.max()>len(q):
        raise ValueError('time')
    x,a=states(q)
    m,target=outcomes(q[:cut],has[:cut],a[:cut],h)
    predictions=np.empty((3,len(requests),17,6))
    rows=[]
    for i in range(17):
        good=np.isfinite(m[:,i])
        v=target[good,i]
        if (v>=cut).any() or (v<=np.flatnonzero(good)).any():
            raise ValueError('maturity')
        for k,signal in enumerate(CHANNELS):
            y,info=forecast(x[:cut,i,k][good],m[good,i],x[requests,i,k])
            rows.append(dict(i=i,signal=signal,first=int(v.min(initial=cut)) if len(v) else -1,
                             last=int(v.max(initial=-1)),**info))
            predictions[k,:,i]=y
    return predictions,rows


def specimens(axis,names,q,has,year):
    for period in list(pd.period_range('2015Q1',str(year-1)+'Q4',freq='Q'))+[pd.Period(str(year),freq='Y')]:
        start,end=np.datetime64(period.start_time,'D'),np.datetime64(period.end_time,'D')
        query=np.flatnonzero((axis>=start)&(axis<=end))
        cut=query[0]
        stop=query[-1]+1
        for h in (1,5,22):
            y,rows=fit(q[:stop],has[:stop],cut,h,query)
            for loc in (0,-1):
                at=query[loc]
                z,_=fit(q[:at],has[:at],cut,h,np.array([at]))
                np.testing.assert_array_equal(y[:,loc],z[:,0])
            m,v=outcomes(q[:stop],has[:stop],states(q[:stop])[1],h)
            m,v=m[query],v[query]
            for r in rows:
                i=r.pop('i')
                r.update(ticker=names[i],labels=int(np.isfinite(m[:,i]).sum()))
                for field in ('first','last'):
                    idx=r[field]
                    r[field]=str(axis[idx]) if idx>=0 else ''
                r['active']=int(r['valid'] and r['labels']>0)
            yield str(period),h,query,y,rows,m,v
