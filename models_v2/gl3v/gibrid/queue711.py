"""K714. Observable implications of partial peer panels, no RV predictions."""
import numpy as np
from hashlib import sha256

CHANNELS='SVA'
MODES=['bounds','complete']


def quantized(panel,axis,names):
    data=np.full((len(axis),len(names)),-1,dtype=np.int64)
    for i,name in enumerate(names):
        a=panel[panel.ticker==name]
        d=a.date.to_numpy('datetime64[D]')
        v=a.rv.to_numpy(float)
        j=axis.searchsorted(d)
        if not (np.all(axis[j]==d) and np.all(np.diff(j)>0) and
                np.isfinite(v).all() and (v>=0).all() and (v<1.e5).all()):
            raise ValueError('calendar or units')
        data[j,i]=np.rint(v*1.e12).astype(np.int64)
        if name=='IRAO':
            data[(axis==np.datetime64('2015-01-20'))&(data[:,i]>=0),i]=-2
    return data


def scales(raw,k):
    # -1 is no session, -2 is a broken observation retained on the clock.
    h=np.zeros((len(k),raw.shape[1]),np.int64)
    for j,row in enumerate(raw.T):
        pos=np.flatnonzero(row!=-1)
        if len(pos)<23:
            continue
        windows=np.lib.stride_tricks.sliding_window_view(row[pos],22)
        order=np.sort(windows,axis=1)
        recent=pos.searchsorted(k)
        use=recent>=23
        batch=order[recent[use]-23]
        h[use,j]=np.where(batch[:,0]<0,0,batch[:,10]+batch[:,11])
    return h


def classify(q,h):
    if q.shape!=h.shape or q.shape[-1]!=16:
        raise ValueError('peers')
    ok=(q>=0)&(h>0)
    n=(~ok).sum(-1)
    majority=(ok&(2*q>h)).sum(-1)
    extreme=(ok&(2*q>4*h)).any(-1)
    need=(~(ok&(2*q>2*h)).any(-1)).astype(int)+(~(ok&(4*q<h)).any(-1)).astype(int)
    lo=np.stack((majority>=8,extreme,need==0),axis=-1)
    hi=np.stack((majority+n>=8,extreme|(n>0),need<=n),axis=-1)
    codes=np.where(lo,1,np.where(hi,2,0))
    return np.concatenate([n[...,None],codes],axis=-1).astype('u1')


def before(raw,k):
    h=scales(raw,k)
    prior=np.full_like(h,-1)
    ok=k>0
    prior[ok]=raw[k[ok]-1]
    result=[]
    for i in range(17):
        take=np.arange(17)!=i
        result.append(classify(prior[:,take],h[:,take]))
    return h,np.stack(result,axis=1)


def labels(raw,axis,h,dates):
    if h.shape!=dates.shape or np.any(dates[~np.isnat(dates)]>axis[-1]):
        raise ValueError('cut')
    z=np.full((*dates.shape,4),255,dtype='u1')
    for i in range(17):
        active=~np.isnat(dates[:,i])
        peer=np.arange(17)!=i
        q=raw[axis.searchsorted(dates[active,i])][:,peer]
        z[active,i]=classify(q,h[active][:,peer])
    return z


def annual(tag,yr,days,names,flags):
    for year in range(2015,yr+1):
        m=days.astype('datetime64[Y]')==np.datetime64(str(year))
        for i,name in enumerate(names):
            x=flags[m,i]
            info={ch+str(t):int((x[:,k+1]==t).sum())
                  for k,ch in enumerate(CHANNELS) for t in range(3)}
            yield dict(branch=tag,year=year,ticker=name,requests=len(x),partial=int((x[:,0]>0).sum()),
                       **info,sha256=sha256(x.tobytes()).hexdigest())


def frequency(inputs,targets,dates):
    mat=np.bincount(inputs[:,1]*3+targets[:,1],minlength=9).reshape(3,3)
    den=mat.sum(1)
    low=mat[:,1]
    high=low+mat[:,2]
    fields={f'c{i}{j}':mat[i,j] for i,j in np.ndindex(3,3)}
    for i in [0,1]:
        fields[f'lo{i}']=low[i]/den[i] if den[i] else None
        fields[f'hi{i}']=high[i]/den[i] if den[i] else None
    left=right=sign=None
    if den[0] and den[1]:
        a=low[1]*den[0]-high[0]*den[1]
        b=high[1]*den[0]-low[0]*den[1]
        left=a/(den[0]*den[1])
        right=b/(den[0]*den[1])
        sign=int(a>0)-int(b<0)
    incomplete=targets[:,0]>0
    return dict(pairs=len(dates),dates=len(np.unique(dates)),partial=incomplete.sum(),
                resolved=(incomplete&(targets[:,1]!=2)).sum(),
                **{'z'+str(i):mat[:,i].sum() for i in range(3)},**fields,
                lower=left,upper=right,sign=sign,
                sha256=sha256(np.column_stack((inputs,targets)).tobytes()).hexdigest())


def support(key,names,v,x,z,current):
    valid=~np.isnat(v)
    for mode in MODES:
        active=(valid&(x[:,:,1]!=2)&(z[:,:,1]!=2))
        ready=current[:,:,1]!=2
        if mode=='complete':
            active&=(x[:,:,0]==0)&(z[:,:,0]==0)
            ready&=current[:,:,0]==0
        counts={'origins':int(active.any(1).sum()),'pooled':len(np.unique(v[active]))}
        for tag,data in [('x',x),('z',z)]:
            for j in (0,1):
                counts[tag+str(j)]=len(np.unique(v[active&(data[:,:,1]==j)]))
        good=counts['origins']>=22 and counts['pooled']>=22 and min(counts.values())>=2
        for i,name in enumerate(names):
            pairs=int(active[:,i].sum())
            usable=int(ready[:,i].sum())
            yield dict(**key,ticker=name,mode=mode,pairs=pairs,usable=usable,**counts,
                       active=int(good and min(pairs,usable)>0))
