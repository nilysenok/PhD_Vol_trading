"""К637. Pooling disjoint components of normalised realised variance."""
import numpy as np
from .queue631 import align, DATES, OTHER, PARENTS, admissible

CHANNELS = 'MIB'
MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]


def signals(days,rv,names,xp,queries):
    j,one,count,p,o,dates = align(days,rv,names,queries)
    limit = count[-1]
    y = rv[one[:limit]]
    jump = xp['jump'][one[:limit]]
    if not ((jump>=0)&(jump<=y)).all():
        raise ValueError('jump')
    hit = y>xp[1][j[:limit]]
    big = 2.*jump>y
    x = np.zeros((*p.shape,8))
    x[:,:,0],x[:,:,1] = o,p
    a,i = np.where(o>=2)
    last = count[a]-1
    recent = hit[last[:,None],OTHER[i]]
    prev = hit[last[:,None]-1,OTHER[i]]
    size = recent.sum(axis=1)
    def coherent(v):
        return 16*(prev&v).sum(axis=1)>size*prev.sum(axis=1)
    x[a,i,2:] = np.column_stack((size>8,hit[last,i],big[last,i],big[last,(i+1)%17],
                                 coherent(recent),coherent(np.roll(recent,-1,axis=1))))
    stats = dict(origins=limit,first=len(np.unique(one[:limit])),active=len(i))
    stats.update({k:int(x[:,:,2+2*t].sum()) for t,k in enumerate(CHANNELS)})
    return x,dates,stats


def train(names,days,features,y,v,base,axis,rv,jump):
    ok = admissible(names,y,v)&(features[:,:,0]>=2)
    i,j = np.where(ok)
    pos = axis.searchsorted(v[ok])
    if (pos>=len(axis)).any() or not np.array_equal(axis[pos],v[ok]):
        raise ValueError('target')
    z = y[ok]
    q = jump[pos,j]
    if not np.array_equal(rv[pos,j],z) or not ((q>=0.)&(q<=z)).all():
        raise ValueError('fact')
    f = base['XP'][ok]
    parts = np.column_stack(((z-q)/f,q/f,z/f))
    return days[i],v[ok],1./ok.sum(axis=1)[i],j,features[ok],parts,2.*q>z


def population(w,ids,r,big):
    n = np.bincount(ids,minlength=17)
    rate = np.bincount(ids[big],minlength=17)/np.maximum(n,1)
    total = np.sum(w*r[:,2])
    pi = np.sum(w*r[:,1])/total if total else 0.
    return np.array([1.-pi,pi,1.]),rate,(rate>np.median(rate)).astype(int)


def hierarchy(w,ids,r,group,prior):
    # All three coordinates travel through identical affine operators.
    levels,mass = [],[]
    center = np.broadcast_to(prior,(1,3))
    for member in [np.zeros(17,int),group,np.arange(17)]:
        keys = member[ids]
        def sums(vals):
            return np.bincount(keys,weights=vals,minlength=member.max()+1)[member]
        m = sums(w)
        a = np.column_stack([sums(w*y) for y in r.T])
        center = (a+22.*center)/(m[:,None]+22.)
        mass.append(m)
        levels.append(center)
    t = np.stack(levels,axis=1)
    np.testing.assert_allclose(t[:,:,:2].sum(axis=2),t[:,:,2],atol=1.e-11,rtol=1.e-10)
    if not (np.isfinite(t)&(t>=0.)).all():
        raise ArithmeticError('parts')
    return t,np.column_stack(mass)


def options(k,t):
    a,b = {'M':(2,0),'I':(0,2),'B':(2,1)}[k]
    return dict(R=t[:,a,0]+t[:,b,1],C=t[:,b,0]+t[:,a,1],
                G=t[:,0,:2].sum(axis=1),U=t[:,2,:2].sum(axis=1))


def state(x,k,u):
    if u=='E':
        return np.zeros(x.shape[:-1],dtype=int)
    return x[...,2+2*CHANNELS.index(k)+(u=='L')].astype(int)


def history(archive,cut):
    if not archive:
        return (0,'',np.empty(0),np.empty(0,int),np.empty((0,8)),
                np.empty((0,3)),np.empty(0,bool))
    s,v,w,ids,xx,r,big = [np.concatenate(t) for t in zip(*archive)]
    if (v>=cut).any() or (s>=v).any() or np.isnat(v).any() or np.isnat(s).any():
        raise ValueError('maturity')
    return len(np.unique(s)),str(v.max()) if len(v) else '',w,ids,xx,r,big


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    n,last,w,ids,xx,r,big = history(archive,cut)
    prior,rate,group = population(w,ids,r,big)
    for k in CHANNELS:
        tables = {}
        for u in 'RLE':
            z = state(xx,k,u)
            for value in range(1 if u=='E' else 2):
                use = z==value
                t,m = hierarchy(w[use],ids[use],r[use],group,prior)
                gap = abs(t[:,:,:2].sum(axis=2)-t[:,:,2]).max(axis=1)
                for i in range(17):
                    row = dict(signal=k,kind=u,state=value,idx=i,active_days=n,last=last,
                               pi=prior[1],rate=rate[i],cohort=group[i],gap=gap[i])
                    for j,label in enumerate('GHU'):
                        row['w'+label],row['c'+label],row['d'+label] = m[i,j],t[i,j,0],t[i,j,1]
                    params.append(row)
                for mode,a in options(k,t).items():
                    if u=='R' or mode=='R':
                        tables.setdefault(mode if u=='R' else u,[]).append(a)
        for mode in MODES:
            table = np.array(tables[mode])
            def issue(features):
                scale = table[state(features,k,mode),np.arange(17)]
                return base['XP'][:len(features)]*np.where((features[:,:,0]>=2)&(n>=22),scale,1.)
            pred[k+mode] = issue(x)
            for prefix in control or []:
                np.testing.assert_array_equal(pred[k+mode][:len(prefix)],issue(prefix))
    if tuple(pred)!=RULES or any(not (np.isfinite(u)&(u>0.)).all() for u in pred.values()):
        raise ValueError('forecast')
    return pred,params,x
