"""K711. Pair contrasts only on jointly observed slots."""
import numpy as np

STATS='length recorded M N R L U T Z'.split()
KEYS='S V A SR VR AR E F'.split()
TESTS={'S':'SR E F V','V':'VR E F','A':'AR E F V S'}
AA,BB=np.triu_indices(51,1)


def contrasts(x):
    obs=np.isfinite(x)
    a,b=x[:,AA]**2,x[:,BB]**2
    valid=obs[:,AA]&obs[:,BB]
    z=np.divide(a-b,a+b,out=np.zeros_like(a),where=valid&((a+b)>0))
    return valid,z


def calculate(mask,n,tot,visible,d,r):
    g=np.zeros((51,51))
    g[AA,BB]=(n>=2)
    g+=g.T.copy()
    w=np.einsum('ij,jk->ik',g,g)
    edges=mask[AA]&mask[BB]
    robust=edges&(n>=2)
    use=robust&(w[AA,BB]>0)
    a,b=AA[use],BB[use]
    involved=np.zeros(51,bool)
    involved[a]=involved[b]=True
    stats=[1,mask.sum(),edges.sum(),(edges&(n>0)).sum(),robust.sum(),len(a),
           (mask&~involved).sum(),int(w[a,b].sum()),int(len(a)>0)]
    if not len(a):
        return stats,np.zeros(8)
    h=np.zeros_like(g)
    h[AA,BB]=np.divide(tot,n,out=np.zeros_like(tot),where=n>=2)
    h-=h.T.copy()
    hg=np.einsum('ij,jk->ik',h,g)
    p=(hg-hg.T)[a,b]/(2*w[a,b])
    terms=np.array([h[a,b],(visible[a]-visible[b])/22.,p])
    xy=np.stack((d[use],r[use]))
    return stats,np.r_[(np.einsum('aj,bj->ab',xy,terms)/len(a)).ravel(),np.abs(xy[0]).mean(),mask.mean()]


def features(dates,x,query):
    if (dates[1:]<=dates[:-1]).any() or x.shape!=(len(dates),51) or np.isinf(x).any():
        raise ValueError('bad input')
    k=dates.searchsorted(query)
    stats=np.zeros((len(query),9),'<i4')
    vals=np.zeros((len(query),8))
    if not len(query) or k.max()<23:
        return stats,vals
    x=x[:k.max()]
    observed=np.isfinite(x)
    valid,body=contrasts(x)
    moved=x.copy()
    for a,m in zip(moved,observed):
        a[m]=np.roll(a[m],1)
    _,rot=contrasts(moved)
    for i,j in enumerate(k):
        if j<23:
            continue
        t=j-1
        sl=slice(t-22,t)
        stats[i],vals[i]=calculate(observed[t],valid[sl].sum(0),body[sl].sum(0),
                                    observed[sl].sum(0),body[t],rot[t])
    if not np.isfinite(vals).all() or np.max(abs(vals))>1+1e-12:
        raise ValueError('bounds')
    return stats,vals


def compare(x,eligible):
    obs=eligible[:,:,None]
    avg=(obs*x).sum(0)/obs.sum(0)
    centered=obs*(x-avg)
    norm=np.sqrt(np.sum(centered**2,axis=(0,1)))
    by=np.sqrt(np.sum(centered**2,axis=0))
    for ch,refs in TESTS.items():
        i=KEYS.index(ch)
        for ref in refs.split():
            j=KEYS.index(ref)
            a,b=norm[i],norm[j]
            cosine=(centered[:,:,i]*centered[:,:,j]).sum()/(a*b) if a*b else 0.
            yes=min(a,b)>1e-12 and abs(cosine)<1.-1e-12
            yield dict(channel=ch,ref=ref,norm=a,other=b,cosine=cosine,
                       remainder=1.-cosine**2,names=int((np.minimum(by[:,i],by[:,j])>1e-12).sum()),
                       passed=int(yes))
