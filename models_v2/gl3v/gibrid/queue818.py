"""K821. Exposure and maturity of disjoint threshold events."""
import numpy as np
from .queue817 import concentration

LABELS=('0','1','2','2w','12')


def sample(batch,cut):
    if not batch:
        return (np.empty(0,dtype='datetime64[D]'),np.empty(0,int),*[np.empty(0) for _ in range(4)])
    s,v,i,y,x,t,a=map(np.concatenate,zip(*batch))
    if not ((s<v)&(v<cut)).all():
        raise ValueError('maturity')
    sq=s.astype('datetime64[M]').astype('i8')//3
    vq=v.astype('datetime64[M]').astype('i8')//3
    if not np.array_equal(sq,vq):
        raise ValueError('quarter')
    if len(np.unique(v.astype('i8')*17+i))!=len(v):
        raise ValueError('repeated outcome')
    return v,i,y,x,t,a


def parts(y,x,t):
    f=np.minimum(x,t)
    g=np.maximum(x,t)
    if not (np.isfinite(y+x+t)&(y>0)&(f>0)).all():
        raise ValueError('scale')
    wide=g>f
    width=2*(g-f)/f
    upper=y>2*g
    tail=y>2*f
    middle=tail&~upper
    assert not (middle&~wide).any()
    masks=(~tail,middle,upper,upper&wide,tail)
    severity=np.where(upper,(y-2*g)/f,0.)
    e1=np.where(middle,(y-2*f)/f,0.)
    e2=severity+upper*width
    ratio=y/f
    base=np.minimum(ratio,2.)
    np.testing.assert_allclose(base+e1+e2,ratio,atol=0.,rtol=1.e-12)
    return wide,masks,dict(excess1=e1,excess2=e2,severity=severity,base=base,
                           mass=ratio,exposure=tail*width/(2+width))


def varied(x):
    return int(len(x)>1 and np.ptp(x)>1.e-12)


def analyze(batch,cut,names,active):
    v,i,y,x,t,a=sample(batch,cut)
    wide,masks,terms=parts(y,x,t)
    _,ix=np.unique(v,return_inverse=True)
    sync=np.bincount(ix.ravel(),weights=masks[2].astype(int))[ix.ravel()]>=9
    terms['sync']=sync*terms['severity']
    def describe(sel):
        fields=dict(n=sel.sum(),zero=(sel&~wide).sum())
        for label,mask in zip(LABELS,masks):
            take=sel&mask
            if label!='12':
                fields['k'+label]=take.sum()
            fields['d'+label]=len(np.unique(v[take]))
        fields.update({key:data[sel].sum() for key,data in terms.items()})
        fields.update(concentration(v[sel],terms['severity'][sel]))
        return fields
    personal=[]
    for j,name in enumerate(names):
        sel=i==j
        z=describe(sel)
        for label,mask in zip(LABELS,masks):
            z['var'+label]=varied(a[sel&mask])
        z['eligibleQ']=z['var0']*z['var12']
        z['eligibleR']=z['var1']*z['var2w']
        z['eligibleS']=z['var2']*int(z['d2']>=3)*varied(terms['severity'][sel&masks[2]])
        personal.append(dict(ticker=name,**z))
    allrows=describe(i>=0)
    for label,mask in zip(LABELS,masks):
        allrows['names'+label]=len(np.unique(i[mask]))
        allrows['var'+label]=sum(r['var'+label] for r in personal)
    allrows['noBand']=sum(0<r['n']==r['zero'] for r in personal)
    allrows['noHit']=sum(r['n']>r['zero'] and r['k1']==0 for r in personal)
    common=active and min(r['n'] for r in personal)>0 and sum(r['n']>=22 for r in personal)>=9
    for channel in 'QRS':
        k='eligible'+channel
        allrows[k]=sum(r[k] for r in personal)
    h=allrows
    h['Q']=int(common and min(h['d0'],h['d12'])>=22 and h['eligibleQ']>=9)
    h['R']=int(common and min(h['d1'],h['d2w'])>=22 and h['eligibleR']>=9)
    h['S']=int(common and h['d2']>=23 and h['share']<.5 and h['eff']>=9 and h['eligibleS']>=9)
    return personal,allrows
