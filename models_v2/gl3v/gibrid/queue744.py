"""K747: probabilities over personal calendar paths, no returns."""
import numpy as np

H=(1,5,22)


def month(t):
    return t.astype('datetime64[D]').astype('datetime64[M]')


def weekday(t):
    return (t+3)%7


def day(t):
    return t-month(t).astype('datetime64[D]').astype(int)+1


def cell(t):
    m=month(t).astype(int)%12+1
    d=day(t)
    return weekday(t)+7*((m==1)&(d<=8)|np.isin(100*m+d,[223,308,501,509,612,1104]))


def flags(a,b):
    return np.stack((b-a>=3,month(a)!=month(b),(weekday(b)==4)&(day(b)<=7))).astype(int)


def pair(a,q,v):
    return 2*flags(a,q)+flags(q,v)


def dates(s,x,h):
    j=x.searchsorted(s)
    ok=(j+h<len(x))&(j+h>=2)&(x[j.clip(max=len(x)-1)]==s)
    i=(j+h).clip(2,len(x)-1)
    return ok,x[i],pair(x[i-2],x[i-1],x[i])


def previous(s,x):
    i=x.searchsorted(s)
    return np.where(i,x[np.maximum(0,i-1)],s-1) if len(x) else s-1


def fixed(s,d,h):
    days=s[:,None]+np.arange(1,67)
    opened=cell(days)<5
    assert opened.sum(1).min()>=h
    rows=np.flatnonzero(opened.ravel())
    end=rows[np.cumsum(opened.sum(1))-opened.sum(1)+h-1]
    v=days.ravel()[end]
    if h==1:
        return np.eye(4)[pair(d,s,v)]
    offset=np.cumsum(opened.sum(1))-opened.sum(1)+h-1
    return np.eye(4)[pair(days.ravel()[rows[offset-2]],days.ravel()[rows[offset-1]],v)]


def empirical(x,s,d,h,A):
    if len(x)<=h:
        return A
    r=x[:-h]
    q=s[:,None]+(x[h-1:-1]-r)
    v=s[:,None]+(x[h:]-r)
    a=np.broadcast_to(d[:,None],q.shape) if h==1 else s[:,None]+(x[h-2:-2]-r)
    obs=pair(a,q,v)
    near=weekday(r)==weekday(s[:,None])
    result=[]
    for j in range(4):
        hit=obs==j
        result.append(((hit&near).sum(2)+hit.mean(2))/(1+near.sum(1)))
    return np.stack(result,axis=-1)


def laws(history,cut):
    union=np.unique(np.concatenate(history))
    if not len(union) or union[-1]>=cut:
        raise ValueError('calendar prefix')
    grid=np.arange(union[0],cut)
    counts=np.array(list(map(len,history)))
    share=(counts+22*counts.mean()/len(union))/(len(union)+22)
    def rate(k):
        n=np.bincount(cell(grid)%k,minlength=k)
        t=np.bincount(cell(union)%k,minlength=k)
        return (t+.5)/(n+1)
    return share,np.tile(rate(7),2),rate(14)


def random_law(s,d,p,A):
    """Probability of the next marked arrival, then sum over times of q."""
    n,D=p.shape
    assert np.all((0<=p)&(p<=1))
    grid=s[:,None]+np.arange(D+1)
    m=month(grid)
    fri=(weekday(grid)==4)&(day(grid)<=7)
    reach=np.zeros((n,D+1))
    mark=np.zeros((3,n,D+1))
    for j in range(D-1,-1,-1):
        a=p[:,j]
        reach[:,j]=a+(1-a)*reach[:,j+1]
        if j+2<=D:
            mark[0,:,j]=(1-a)*(1-p[:,j+1])*reach[:,j+2]
        mark[1,:,j]=np.where(m[:,j]!=m[:,j+1],reach[:,j],(1-a)*mark[1,:,j+1])
        mark[2,:,j]=a*fri[:,j+1]+(1-a)*mark[2,:,j+1]
    law={h:np.zeros_like(B) for h,B in A.items()}
    last=max(A)
    counts=np.zeros((n,last))
    counts[:,0]=1
    old=counts.copy()
    ancient=counts.copy()
    prev_month=np.zeros_like(counts)
    for j in range(D+1):
        if j:
            a=p[:,j-1,None]
            prev_month=np.where((m[:,j]!=m[:,j-1])[:,None],counts,prev_month)
        for h in law:
            if j<h-1 or (j>0 and h==1):
                continue
            if h==1:
                b=np.ones(n)
                f=flags(d,s)
            else:
                k=h-2
                b=counts[:,k]*a[:,0]
                gap=np.zeros(n) if j<3 else a[:,0]*(1-p[:,j-2])*(1-p[:,j-3])*ancient[:,k]
                f=np.stack([gap,a[:,0]*prev_month[:,k],b*fri[:,j]])
            c=mark[:,:,j]
            other=reach[:,j]-c
            for i,y in enumerate((b-f,f)):
                law[h][:,:,2*i]+=y*other
                law[h][:,:,2*i+1]+=y*c
        if j:
            prev_month*=1-a
            tmp=counts*(1-a)
            tmp[:,1:]+=counts[:,:-1]*a
            ancient,old,counts=old,counts,tmp
    tails={}
    for h,v in law.items():
        tail=counts[:,:h].sum(1)
        v+=tail[None,:,None]*A[h]
        assert v.min()>=-1.e-13 and np.max(np.abs(v.sum(-1)-1))<1.e-12
        tails[h]=tail.max()
    return law,tails


def issue(x,s,cut,hs=H):
    old=[y[y<cut] for y in x]
    pi,w,u=laws(old,cut)
    cells=cell(s[:,None]+np.arange(1,67))
    out={h:[] for h in hs}
    tails={h:np.zeros(5) for h in hs}
    cache={}
    for i,y in enumerate(x):
        d=previous(s,y)
        key=(old[i].tobytes(),d.tobytes())
        if key not in cache:
            A={h:fixed(s,d,h) for h in hs}
            E={h:empirical(old[i],s,d,h,A[h]) for h in hs}
            runs=[random_law(s,d,L[cells],A) for L in (w*pi[i],u,u*pi[i])]
            cache[key]={}
            for h in hs:
                if h>=5:
                    for wd in np.unique(weekday(s)):
                        assert np.ptp(E[h][0,weekday(s)==wd],axis=0).max()<1.e-12
                cache[key][h]=np.stack([A[h],E[h]]+[v[h] for v,t in runs],axis=1)
                tails[h][2:]=np.maximum(tails[h][2:],[t[h] for v,t in runs])
        for h in hs:
            out[h].append(cache[key][h])
    return {h:np.stack(v,axis=3) for h,v in out.items()},tails
