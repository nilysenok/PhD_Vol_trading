"""K772. Paired-law analogues, with one common pool of mature donor labels."""
import numpy as np
from .queue759 import even
from .queue746 import trainmask

G=10000


def features(z):
    out=np.zeros((*z.shape[:-1],14),dtype='<i8')
    bits=np.arange(8)[:,None]>>np.array([2,1,0])&1
    design=np.column_stack((bits,bits[:,[0,0,1]]*bits[:,[1,2,2]]))
    use=(z[...,18]>0)&(z[...,28]>0)
    out[...,0]=use
    for j,k in [(10,1),(20,7)]:
        row=z[...,j:j+8][use]
        n=row.sum(1)
        if not (n>0).all():
            raise ValueError('table')
        a,b=np.divmod((row@design)*G,n[:,None])
        out[...,k:k+6][use]=a+((b*2>n[:,None])|((b*2==n[:,None])&(a%2==1)))
    out[...,13][use]=[even(int(x),10**8) for x in z[...,51][use]]
    return out


def neighbours(past,current):
    diff=current[:,None,1:13]-past[None,:,1:13]
    base=12*G*G+50*np.sum(diff*diff,axis=2)
    full=base+600*(current[:,None,13]-past[None,:,13])**2
    if not (full>=base).all() or not (base>0).all():
        raise OverflowError('distances')
    # Reduce each ratio instead of comparing products outside signed int64.
    common=np.gcd(base,full)
    m,n=base//common,full//common
    changed=((m!=m[:,:1])|(n!=n[:,:1])).any(1)
    weights=[]
    for a in (base,full):
        w=1.0/a
        weights.append(w/w.sum(1,keepdims=True))
    tv=np.abs(weights[0]-weights[1]).sum(1)/2
    tv[~changed]=0
    return weights,changed,tv


def sample(names,s,y,v,z,x,cut):
    ok=trainmask(names,y,v)
    if not ((s[:,None]<v)&(v<cut))[ok].all():
        raise ValueError('immature')
    j,i=np.where(ok)
    cohort=(v[:,:,None]==v[:,None,:])&ok[:,None,:]&~np.eye(17,dtype=bool)
    donors=cohort[j,i].sum(1)
    loose=ok.sum(1)[j]-1
    return s[j],v[ok],i,x[ok],donors,loose,z[...,51][ok]


def profile(past,current,y):
    days,targets,_,x,donors,loose,signal=past[:7]
    observed=x[:,0]>0
    accepted=observed&(donors>=9)
    seen=current[:,0]>0
    n=int(accepted.sum())
    counts=dict(nold=len(x),measured=observed.sum(),loose=(observed&(loose>=9)).sum(),
                n=n,partial=(accepted&(donors<16)).sum(),low=donors[accepted].min() if n else 0,
                nz=(signal[accepted]!=0).sum(),dates=len(np.unique(targets[accepted])),
                donors=donors[accepted].sum(),seen=seen.sum())
    if n<2 or not seen.any():
        return dict(**counts,actions=0,changed=0,eligible=0,tv=0.,max_tv=0.,
                    min0=0.,mean0=0.,min1=0.,mean1=0.,personal=0.),days[accepted]
    weights,changed,tv=neighbours(x[accepted],current[seen])
    e,f=[1/np.square(w).sum(1) for w in weights]
    row=dict(**counts,actions=seen.sum(),changed=changed.sum(),eligible=(changed&(y[seen]>0)).sum(),
             tv=tv.mean(),max_tv=tv.max(),min0=e.min(),mean0=e.mean(),min1=f.min(),mean1=f.mean(),
             personal=(f/(f+22)).mean())
    return row,days[accepted]


def by_name(old,cut):
    if old:
        data=tuple(map(np.concatenate,zip(*old)))
        if not ((data[0]<data[1])&(data[1]<cut)).all():
            raise ValueError('immature')
        return [tuple(x[data[2]==i] for x in data) for i in range(17)]
    empty=np.zeros(0,dtype=int)
    return [(empty,empty,empty,np.empty((0,14),int),empty,empty,empty)]*17
