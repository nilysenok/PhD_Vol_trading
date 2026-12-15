"""K745. Timing within a personal future path. No fitted model."""
import numpy as np
from .pair591 import labels

LEVELS=(23,12,6,3,2)
KEYS=('A','L','C','P')
BROKEN=np.datetime64('2015-01-20')


def daily(frame):
    d=frame.date.to_numpy('datetime64[D]')
    r=np.rint(frame.rv.to_numpy()*1.e12)
    if not ((r>=0)&(r<2**53)).all() or not (np.diff(d)>np.timedelta64(0,'D')).all():
        raise ValueError('history')
    return d,r.astype(np.int64)


def observe(frame,axis,broken):
    d,q=daily(frame)
    idx=d.searchsorted(axis)
    out=np.full((len(axis),10),-1,dtype='<i8')
    for j in np.flatnonzero(idx>=44):
        t=idx[j]
        if broken and d[t-44]<=BROKEN<=d[t-1] and BROKEN in d[t-44:t]:
            continue
        O=q[t-44:t-22].sum()
        last=q[t-22:t]
        B=last.sum()
        if O<=0 or B<=0:
            continue
        high=22*last>2*O
        pos=np.flatnonzero(high)+1
        size=len(pos)
        dist=np.dot(pos,2*np.arange(size)+1-size)
        run=22 if high.all() else int(np.argmin(high[::-1]))
        adj=(high[1:]&high[:-1]).sum()
        out[j]=O,B,last[-5:].sum(),last[-2],last[-1],size,pos[-1] if size else 0,adj,run,dist
    return out


def features(a):
    old,b,f,p,y,k,m,adj,run,total=a.astype(float).T
    if (old<=0).any() or (b<=0).any():
        raise ValueError('inactive')
    level=(22*f-5*b)/(22*f+5*b)
    down=(p-y)/np.maximum(p+y,1.)
    wave=np.full(len(k),np.nan)
    w=k>=2
    wave[w]=(2*total[w]/(k[w]*(k[w]-1))-m[w]*(k[w]+1)/(3*k[w]))/21
    return dict(F=level,D=down,W=wave)


def paths(panel,names,axis,h,raw):
    y,tp=labels(panel,axis,names,h)
    observed=~np.isnat(tp)
    eligible=raw[:,:,0]>=0
    broken=np.zeros_like(observed)
    data=np.zeros((*observed.shape,h+1),dtype=np.int64)
    for i,name in enumerate(names):
        frame=panel[panel.ticker==name]
        d,q=daily(frame)
        t=d.searchsorted(axis)
        ok=(t+h<len(d))&(axis==d[np.minimum(t,len(d)-1)])
        assert np.array_equal(ok,observed[:,i])
        slots=t[ok,None]+np.arange(h+1)
        assert np.array_equal(tp[ok,i],d[slots[:,-1]])
        assert np.array_equal(y[ok,i],frame.rv.to_numpy()[slots[:,-1]])
        if name=='IRAO':
            broken[ok,i]=(d[slots]==BROKEN).any(1)
        data[ok,i]=q[slots]
    if (tp[observed]>axis[-1]).any():
        raise ValueError('block')
    good=eligible&observed&~broken
    masks=dict(ready=eligible,paths=observed,missing=observed&~eligible,broken=observed&eligible&broken,
               valid=good,wave=good&(raw[:,:,5]>=2))
    t,i=np.where(good)
    return masks,(axis[t],tp[good],i,raw[good],data[good])


def contrasts(bits):
    H=bits.shape[1]
    result=dict(A=bits.mean(1),L=bits[:,-1].astype(float),
                lo=bits.all(1).astype(float),hi=bits.any(1).astype(float))
    m=H
    c=np.zeros(len(bits))
    while m>=2:
        left=m//2
        gap=bits[:,-(m-left):].mean(1)-bits[:,-m:-(m-left)].mean(1)
        value=gap*(left/m)
        result['b'+str(m)]=value
        if m>2:
            c+=value
        m-=left
    result.update(C=c,P=result['b2'])
    np.testing.assert_allclose(result['A']+c+result['P'],result['L'],atol=1.e-14,rtol=0.)
    return result


def summarize(s,v,i,x,y,keep,h):
    mask=keep&np.isfinite(x)
    day,ix,n=np.unique(s[mask],return_inverse=True,return_counts=True)
    date,iv=np.unique(v[mask],return_inverse=True)
    a=x[mask]
    z={k:b[mask] for k,b in y.items()}
    row=dict(n=len(a),days=len(day),dates=len(date),names=len(np.unique(i[mask])),
             nonzero=(a!=0).sum(),daysC=len(np.unique(ix[abs(z['C'])>1.e-12])),
             daysP=len(np.unique(ix[z['P']!=0])),discord=(z['P']!=0).sum())
    if not len(a):
        return dict(**row,flag=0)
    w=1./n[ix]/len(day)
    center=np.sum(w*a)
    row['x']=center
    for name,value in z.items():
        avg=np.sum(w*value)
        term=w*(a-center)*(value-avg)
        cov=term.sum()
        if name.startswith('b'):
            row[name]=cov
        else:
            row[name]=avg
        if name in KEYS:
            row['cov'+name]=cov
            rest=cov-np.bincount(iv,weights=term)
            row['flip'+name]=int((rest*np.sign(cov)<-1.e-12).sum()) if abs(cov)>1.e-12 else 0
    if abs(row['covL']-row['covA']-row['covC']-row['covP'])>1.e-12:
        raise ArithmeticError('identity')
    return row


def moments(names,axis,packet,h,outer):
    s,v,i,raw,data=packet
    groups=[('all','all',np.ones(len(s),bool))]
    if outer:
        groups.extend(('ticker',name,i==j) for j,name in enumerate(names))
        groups.extend(('month',str(m),s.astype('datetime64[M]')==m)
                      for m in axis[0].astype('datetime64[Y]').astype('datetime64[M]')+np.arange(12))
    signals=features(raw)
    for base,r in [('R',1),('O',0)]:
        y=contrasts(22*data>2*raw[:,r,None])
        for signal,x in signals.items():
            for kind,key,keep in groups:
                row=summarize(s,v,i,x,y,keep,h)
                needed=['covA','covL'] if signal=='F' else ['covP']+(['covC'] if h>1 else [])
                row['flag']=int(all(row.get(k,0.)>1.e-12 for k in needed))
                yield dict(base=base,signal=signal,axis=kind,key=key,**row)
