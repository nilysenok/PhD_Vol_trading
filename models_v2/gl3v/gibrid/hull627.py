"""К630. Exact feasibility of one two-dimensional action on three anchors."""
from fractions import Fraction as Q
import numpy as np
from .net624 import states,PARENTS,admissible

CHANNELS = 'VJD'
ANCHORS = ('XP','T','OR')
MODELS = tuple(a+k for a in CHANNELS for k in 'RTOMC')
RULES = PARENTS+MODELS
BASE = {r:dict(T='T',O='OR').get(r[1],'XP') for r in MODELS}
PAIRS = [(k+a,k+b if b=='M' else b) for k in CHANNELS
         for a,b in [('R','XP'),('T','T'),('O','OR'),('R','M')]]


def signals(st,days):
    d,u,j,ok,_ = st
    valid = ok&((j>=0)&(j<=1)).all(axis=1)
    i = d.searchsorted(days)-1
    if (i<1).any():
        raise ValueError('history')
    use = valid[i]&valid[i-1]
    z = np.zeros((len(days),17,7))
    z[use,:,0] = 1.
    a = i[use]
    rev = np.where(u[a]*u[a-1]<0.,np.minimum(abs(u[a]),abs(u[a-1])),0.)
    for k,x in enumerate((u[a]*(1.-j[a]),j[a]-j[a-1],rev)):
        m = x.mean(axis=1,keepdims=True)
        z[use,:,1+2*k] = m/np.sqrt(2.)
        z[use,:,2+2*k] = (x-m)/2./np.sqrt(2.)
    if np.max(np.linalg.norm(z[:,:,1:].reshape(-1,2),axis=1),initial=0.)>1.:
        raise ArithmeticError('energy')
    return z,np.stack((d[i],d[i-1]),axis=1)


def combine(points,w):
    return tuple(sum(b*x for b,x in zip(w,col)) for col in zip(*points))


def dot(a,b):
    return sum(u*v for u,v in zip(a,b))


def cross(p,q):
    return p[0]*q[1]-p[1]*q[0]


def verify(points,w,a):
    if min(w)<0 or sum(w)!=1 or combine(points,w)!=a or any(dot(p,a)<dot(a,a) for p in points):
        raise ArithmeticError('projection certificate')


def closest(points):
    values = []
    for i,j in [(0,1),(1,2),(2,0)]:
        p = points[i]
        diff = tuple(v-u for u,v in zip(p,points[j]))
        sq = dot(diff,diff)
        t = min(Q(1),max(Q(0),-dot(diff,p)/sq)) if sq else Q(0)
        weights = [Q(0)]*3
        weights[i],weights[j] = 1-t,t
        values.append(tuple(weights))
    areas = [cross(points[i],points[j]) for i,j in [(1,2),(2,0),(0,1)]]
    det = sum(areas)
    if det and all(a*det>=0 for a in areas):
        values.append(tuple(a/det for a in areas))
    def size(w):
        a = combine(points,w)
        return dot(a,a)
    w = min(values,key=size)
    a = combine(points,w)
    verify(points,w,a)
    return w,a


def exact(xs,r,n):
    # Accumulate products of binary64 numbers on their exact dyadic grids.
    # Python integers avoid premature rounding in r-1 and in summation.
    partial = {}
    for value,ratio,count in zip(xs,r,n):
        x,b = float(value).as_integer_ratio()
        t,d = float(ratio).as_integer_ratio()
        den = b*d*int(count)
        partial[den] = partial.get(den,0)+x*(t-d)
    return sum((Q(v,d) for d,v in partial.items()),Q(0))


def train(names,days,features,y,v,base):
    ok = admissible(names,y,v)&(features[:,:,0]>0)
    i,j = np.where(ok)
    n = ok.sum(axis=1)[i]
    r = np.column_stack([y[ok]/base[k][ok] for k in ANCHORS])
    if not np.isfinite(r).all() or (days[i]>=v[ok]).any():
        raise ValueError('training')
    current = features[i,j,1:]
    false = features[i,(j+1)%17,1:]
    xs = np.stack((current,false),axis=1).reshape(len(i),2,3,2)
    if not np.array_equal(xs[:,0,:,0],xs[:,1,:,0]):
        raise ValueError('shift')
    grad = np.empty((2,3,3,2),dtype=object)
    for k,m,p,q in np.ndindex(grad.shape):
        grad[k,m,p,q] = exact(xs[:,k,m,q],r[:,p],n)
    return days[i],v[ok],1./n,r,xs,grad


def fit(x,r,w,a):
    v = np.array(a,dtype=float)
    norm = np.hypot(*v)
    if norm==0.:
        if any(a):
            raise ArithmeticError('underflow')
        return v,0.,0.,np.zeros(3)
    unit = -v/norm
    z = np.einsum('ij,j->i',x,unit)
    def score(t):
        return 22.*t-norm+np.sum(w*t*z*z/(1.+t*z))
    lo,hi = 0.,.5
    if score(hi)<=0.:
        t,err = hi,0.
    else:
        for _ in range(60):
            t = (lo+hi)/2.
            u = score(t)
            if u==0.:
                break
            if u>0.:
                hi = t
            else:
                lo = t
        err = abs(score(t))
    d = z[:,None]*t
    sums = np.sum(w[:,None]*(d*r-np.log1p(d)),axis=0)
    if not (err<=1.e-9 and np.isfinite(sums).all()):
        raise ArithmeticError('stationarity')
    return t*unit,norm,err,sums


def apply(archive,cut,x,base):
    pred = dict(base)
    params,certs = [],[]
    n,last = 0,''
    grad = np.full((2,3,3,2),Q(0),dtype=object)
    if archive:
        s,v,w,r,xx = [np.concatenate(t) for t in zip(*(a[:-1] for a in archive))]
        if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
            raise ValueError('maturity')
        n = len(np.unique(s))
        if n:
            last = str(v.max())
        for batch in archive:
            grad += batch[-1]
    for i,k in enumerate(CHANNELS):
        for suffix in 'RMC':
            mode = int(suffix=='C')
            points = grad[mode,i]
            if suffix=='M':
                a = combine(points,[Q(1,3)]*3)
            else:
                weights,a = closest(points)
                record = dict(rule=k+suffix)
                for j,p in enumerate(points):
                    record['g'+str(j)+'0'],record['g'+str(j)+'1'] = map(str,p)
                record.update({'w'+str(j):str(t) for j,t in enumerate(weights)})
                certs.append(dict(**record,a0=str(a[0]),a1=str(a[1]),squared=str(dot(a,a))))
            if n>=22:
                theta,norm,err,ds = fit(xx[:,mode,i],r,w,a)
            else:
                theta,norm,err,ds = np.zeros(2),np.hypot(*map(float,a)),0.,np.zeros(3)
            if suffix!='M' and max(ds)>1.e-9:
                raise ArithmeticError('common loss')
            params.append(dict(rule=k+suffix,active_days=n,last=last,norm=norm,t0=theta[0],
                               t1=theta[1],gradient=err,d0=ds[0],d1=ds[1],d2=ds[2]))
            z = x[:,:,1+2*i:3+2*i]
            if mode:
                z = np.roll(z,-1,axis=1)
            den = 1.+np.einsum('tij,j->ti',z,theta)
            for letter in ('RTO' if suffix=='R' else suffix):
                key = k+letter
                pred[key] = base[BASE[key]]/den
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,certs
