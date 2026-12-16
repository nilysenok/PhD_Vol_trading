"""K815. Conditional coactivation counts for disjoint pairs of triples."""
import numpy as np


def cells(active,first,second):
    n,u,v,p=[x.sum((1,2),dtype=np.int64) for x in
             (active,active&first,active&second,active&first&second)]
    lo,hi=np.maximum(0,u+v-n),np.minimum(u,v)
    w=hi-lo
    contrast=n*p-u*v
    assert ((lo<=p)&(p<=hi)&((w>0)|(contrast==0))).all()
    return n,u,v,p,w,contrast


def identity(z):
    m=(z!=0).sum(axis=1,keepdims=True)
    total=z.sum(axis=1,keepdims=True)
    e=np.where(z!=0,m*z-total,0)
    assert not e.sum(axis=1).any()
    energy=(e*e).sum((1,2))
    repeat=((e!=0).sum(axis=2)>1).sum(axis=1)
    k=(e.sum(axis=2)**2).sum(axis=1)-energy
    assert ((repeat>0)|(k==0)).all()
    return energy,repeat,k


def phase(x):
    # Axes are morning, donor, slot and field. Last unpaired slot is omitted.
    assert x.shape[2] in (16,17)
    y=x[:,:,:16]
    day=y[:,:,0,0]
    state=y[:,:,:,1]>=3
    r=y[:,:,:,2]
    pair=state[:,:,::2]&state[:,:,1::2]
    out=np.empty((*r.shape[:2],17),dtype='<i8')
    for i in range(day.shape[1]):
        same=day==day[:,[i]]
        same[:,i]=False
        mask=same[:,:,None]&pair[:,i:i+1]&pair
        live=mask.sum(1)>=9
        mask&=live[:,None,:]
        own=r[:,i:i+1]
        z=np.repeat(mask,2,axis=2)*own*r
        aligned=cells(z!=0,own>0,r>0)
        a,b=own[:,:,::2],own[:,:,1::2]
        c,d=r[:,:,::2],r[:,:,1::2]
        early=(a==0)&(d==0)&(b*c!=0)
        late=(b==0)&(c==0)&(a*d!=0)
        lag=cells(mask&(early|late),early,b*c+a*d>0)
        out[:,i]=np.stack([live.sum(1),mask.sum((1,2)),*aligned,*lag,*identity(z)],axis=1)
    return out


def measure(f):
    return np.stack([phase(f[:,:,k::3]) for k in range(3)],axis=2)


def summarize(z):
    fields='pairs donors An Au Av Ap Aw Ad Ln Lu Lv Lp Lw Ld CE CR CK'.split()
    d=dict(days=len(z),live=int((z[:,0]>0).sum()))
    d.update({k:int(a) for k,a in zip(fields,z.sum(0))})
    ok=[]
    for label,idx in [('A',[2,6,7]),('L',[8,12,13]),('C',[14,15,16])]:
        n,w,score=z[:,idx].T
        for key,test in zip(('nz','free','plus','minus'),[n>0,w>0,score>0,score<0]):
            d[label+key]=int(test.sum())
        ok.append(d['live']>=22 and d[label+'nz']>=22 and d[label+'free']>=2 and
                  d[label+'plus']>=1 and d[label+'minus']>=1)
    return d,np.array(ok)
