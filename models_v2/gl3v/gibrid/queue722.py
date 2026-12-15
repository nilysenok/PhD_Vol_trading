"""K725. Constrained actions on joint horizon triples."""
import numpy as np
from .cache621 import PARENTS
from .queue639 import split as reciprocal, CHANNELS as AXES
from . import queue721

PARTS='TGPXYD'
CHANNELS=dict(A='AT',B='BT',C='CT')
MODELS=[k+t for k in CHANNELS for t in PARTS]
PAIRS=[(r,p) for k,r in CHANNELS.items() for p in ('XP',k+'D')]


def controls(s):
    return list(PARENTS)+[k for k in MODELS if k[0]==s and k!=CHANNELS[s]]


def split(y,pred):
    keys={k+'R':r for k,r in zip(AXES,CHANNELS.values())}
    for row in reciprocal(y,dict(XP=pred['XP'],**{s:pred[r] for s,r in keys.items()})):
        row['signal']=keys[row['signal']]
        yield row


DIRECTIONS=dict(Z=np.ones(3),W=np.array([-25.,-13.,38.])/38,V=np.array([-17.,21.,-4.])/21)
PRIMARY=dict(A='V',B='Z',C='W')
ALTERNATE=dict(A='J',B='B0',C='R')


def specifications(ch):
    axis=PRIMARY[ch]
    yield 'T',ch,axis
    for part,other in zip('XY',[k for k in DIRECTIONS if k!=axis]):
        yield part,ch,other
    yield 'D',ALTERNATE[ch],axis


def vector(x,signal,axis):
    return x[:,:,queue721.FIELDS.index(signal),None]*DIRECTIONS[axis]


def support(key,names,v,x,current):
    valid=~np.isnat(v)
    full=valid.all(2)
    ch=key['channel']
    ix=queue721.FIELDS.index(ch)
    used=full&(abs(x[:,:,ix])>1.e-10)
    dates=[len(np.unique(v[:,:,j][used])) for j in range(3)]
    origins=used.any(1).sum()
    ready=origins>=22 and min(dates)>=22 and used.sum(0).min()>=2
    latest=(abs(current[:,:,ix])>1.e-10).sum(0)
    if ready and min(latest)==0:
        raise ValueError('unavailable signal')
    for i,name in enumerate(names):
        partial=valid[~full[:,i],i].sum(0)
        yield dict(**key,ticker=name,full=full[:,i].sum(),p1=partial[0],p5=partial[1],p22=partial[2],
                   pairs=used[:,i].sum(),usable=latest[i],origins=origins,v1=dates[0],v5=dates[1],
                   v22=dates[2],active=int(ready))


def optimize(d,r,full):
    z=d[full]
    target=r[full]
    ids=np.nonzero(full)[1]
    weight=1./full.sum(1)[np.nonzero(full)[0]]
    if not (np.isfinite(target)&(target>=0)&(abs(z)<=1)).all():
        raise ValueError('inputs')
    linear=(target*z).mean(1)
    def derivative(theta):
        common=linear-(z/(1+theta[0]*z)).mean(1)
        personal=linear-(z/(1+theta[1:][ids,None]*z)).mean(1)
        return np.r_[(common*weight).sum(),np.bincount(ids,weights=personal,minlength=17)]+22*theta
    lo=np.full(18,-.5)
    hi=-lo
    left=derivative(lo)>=0
    right=derivative(hi)<=0
    zero=derivative(np.zeros(18))==0
    for _ in range(64):
        mid=(lo+hi)/2
        below=derivative(mid)<0
        lo=np.where(below,mid,lo)
        hi=np.where(below,hi,mid)
    theta=np.select([left,right,zero],[-.5,.5,0.],(lo+hi)/2)
    grad=derivative(theta)
    info=np.bincount(ids,weights=(z*z).mean(1),minlength=17)
    w=info/(info+22.)
    est=theta[0]+w*(theta[1:]-theta[0])
    if not np.isfinite(grad).all() or np.max(abs(est))>.5+1.e-14:
        raise ValueError('coefficients')
    return theta,grad,info,w,est


def fit(key,names,x,y,xp,v,warm):
    ch=key['channel']
    params=[]
    coefs={}
    if not warm:
        return params,coefs
    obs=~np.isnat(v)
    if not np.array_equal(obs,np.isfinite(y)):
        raise ValueError('labels')
    for part,signal,axis in specifications(ch):
        d=vector(x,signal,axis)
        theta,grad,info,w,est=optimize(d,y/xp,obs.all(2))
        coefs[part]=(signal,axis,est)
        if part=='T':
            coefs['G']=(signal,axis,np.repeat(theta[0],17))
            coefs['P']=(signal,axis,theta[1:])
        for i,name in enumerate(names):
            params.append(dict(**key,part=part,signal=signal,axis=axis,ticker=name,
                               G=theta[0],P=theta[i+1],I=info[i],weight=w[i],theta=est[i],
                               gradG=grad[0],gradP=grad[i+1]))
    return params,coefs


def predict(current,xp,coefs):
    for part in PARTS:
        if not coefs:
            yield part,xp
            continue
        signal,axis,theta=coefs[part]
        denom=1+theta[None,:,None]*vector(current,signal,axis)
        val=xp/denom
        if not (np.isfinite(val)&(val>0.)&(denom>=.5-1.e-14)).all():
            raise ValueError('price')
        yield part,val
