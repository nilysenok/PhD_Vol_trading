"""K718. Order given the unordered pair."""
import numpy as np
from hashlib import sha256
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES
from . import queue711

PARTS='HRMLXW'
CHANNELS=dict(S='SR',V='VR',A='AR')
MODELS=[k+t for k in CHANNELS for t in PARTS]
PAIRS=[(r,p) for k,r in CHANNELS.items() for p in ('XP',k+'H')]


def controls(s):
    return list(PARENTS)+[k for k in MODELS if k[0]==s and k!=CHANNELS[s]]


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    for row in reciprocal(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})):
        row['signal']=keys[row['signal']]
        yield row



def scale(raw,end):
    h=np.zeros((len(end),17),np.int64)
    for j,col in enumerate(raw.T):
        pos=np.flatnonzero(col!=-1)
        if len(pos)<22:
            continue
        n=pos.searchsorted(end)
        ok=n>=22
        rows=np.lib.stride_tricks.sliding_window_view(col[pos],22)[n[ok]-22]
        ordered=np.sort(rows,axis=1)
        h[ok,j]=np.where(ordered[:,0]<0,0,ordered[:,10]+ordered[:,11])
    return h


def change(raw,end):
    h=scale(raw,end)
    first,second=raw[end],raw[end+1]
    result=np.zeros((len(end),17,3,4),dtype='i1')
    for i in range(17):
        donors=np.arange(17)!=i
        m=h[:,donors]
        u,w=first[:,donors],second[:,donors]
        v=queue711.classify(u,m).astype('i1')
        z=queue711.classify(w,m).astype('i1')
        ok=(v[:,0]==0)&(z[:,0]==0)
        result[:,i,:,0]=ok[:,None]
        result[:,i,:,1]=v[:,1:]+z[:,1:]
        result[:,i,:,2]=z[:,1:]-v[:,1:]
        breadth=(2*w>m).sum(1)-(2*u>m).sum(1)
        result[:,i,:,3]=(abs(breadth)>=4)[:,None]
    return result


def signals(raw,k):
    if (k<0).any() or (k>len(raw)).any():
        raise ValueError('query')
    ans=np.zeros((len(k),17,3,5),dtype='i1')
    valid=k>=4
    if valid.any():
        late=change(raw,k[valid]-2)
        early=change(raw,k[valid]-4)
        use=(late[:,:,:,0]&early[:,:,:,0]).astype(bool)
        both=np.concatenate((late,early[:,:,:,2:3]),axis=-1)
        both[~use]=0
        ans[valid]=both
    return ans


def cell(x,r):
    n=len(r)
    m=r.mean()
    if not (n and m>0 and (r>=0.).all() and np.isfinite(r).all()):
        raise ValueError('cell')
    level,t=x[:,1],x[:,2]
    w=(level+t)//2
    params=dict(n=n,m=m)
    def averages(label,s,size):
        count=np.bincount(s,minlength=size)
        totals=np.bincount(s,r,minlength=size)
        y=(totals+22*m)/(count+22)
        y[count==0]=m
        for a,b in enumerate(y):
            params[label+str(a)]=b
        return y/m
    level_price=averages('M',level,3)
    last_price=averages('W',w,2)
    turning=level==1
    u=r[turning]
    base=u.mean() if len(u) else None
    params['turn']=base
    controls=[]
    for j,label in enumerate('tbl',2):
        groups=x[turning,j]
        sizes=[(groups==k).sum() for k in (-1,0,1)]
        least=min((size for size in sizes if size),default=0)
        weight=least/(least+22)
        value=np.ones(3)
        for k,size in enumerate(sizes):
            mark=u[groups==k-1].mean() if size else None
            if size and size<len(u) and base>0:
                value[k]+=weight*(mark-base)/base
            params[label+str(k)+'_n']=size
            params[label+str(k)+'_r']=mark
        params[label+'_weight']=weight
        np.testing.assert_allclose(value@sizes,len(u),atol=1.e-11,rtol=1.e-11)
        controls.append(value)
    return (level_price,last_price,np.array(controls)),params


def fit(key,names,v,x,y,xp,current,release):
    valid=(~np.isnat(v))&(x[:,:,0]==1)
    pool=dict(origins=valid.any(1).sum(),pooled=len(np.unique(v[valid])),
              down=len(np.unique(v[valid&(x[:,:,2]==-1)])),
              up=len(np.unique(v[valid&(x[:,:,2]==1)])))
    enough=min(pool['origins'],pool['pooled'])>=22 and min(pool.values())>=2
    info=[]
    samples=[]
    for i,name in enumerate(names):
        ok=valid[:,i]
        dates=v[ok,i]
        r=y[ok,i]/xp[ok,i]
        if not (np.isfinite(r)&(r>=0)).all():
            raise ValueError('outcome')
        a=x[ok,i]
        samples.append((a,r))
        counts={}
        for val,label in enumerate(('neg','zero','pos'),-1):
            use=a[:,2]==val
            counts[label]=int(use.sum())
            counts['d'+label]=len(np.unique(dates[use]))
        pos=int((r>0).any())
        live=current[:,i,0].sum()
        info.append(dict(**key,ticker=name,pairs=len(r),dates=len(np.unique(dates)),usable=live,
                         missing=len(current)-live,sha256=sha256(current[:,i].tobytes()).hexdigest(),
                         **counts,**{'l'+str(k):(a[:,1]==k).sum() for k in range(3)},
                         positive=pos,**pool,active=int(enough and pos and live>0),
                         reliable=int(min(counts['dneg'],counts['dpos'])>=2)))
    warm=enough and all(row['positive'] for row in info)
    if warm and not all(row['active'] for row in info):
        raise ValueError('coverage')
    params=[]
    models={}
    if release and warm:
        for i,sample in enumerate(samples):
            models[i],row=cell(*sample)
            params.append(dict(**key,ticker=names[i],**row))
    return info,params,models


def predict(models,x,xp):
    f=np.repeat(xp[...,None],6,axis=-1)
    for i,(base,last,controls) in models.items():
        use=x[:,i,0]==1
        a=x[use,i]
        parent=base[a[:,1]]
        response=controls[np.arange(3),a[:,2:]+1]
        response[a[:,1]!=1]=1.
        w=(a[:,1]+a[:,2])//2
        f[use,i]*=np.column_stack((parent,parent[:,None]*response,response[:,0],last[w]))
    return f
