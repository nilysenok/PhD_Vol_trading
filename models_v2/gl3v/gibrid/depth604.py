"""K607. Overlap of the magnitudes of mature errors, by target date."""
import numpy as np
from .severity603 import inputs,past,ref

CHANNELS = 'SGI'
BITS = (4,1,2)
RULES = ('B','XP')+tuple(s+t for s in CHANNELS for t in 'RHVTQOE')
PAIRS = np.triu_indices(16,1)


def mark(e,others):
    """S,G,I for real, equal breadth, equal aggregate alternatives."""
    valid = np.isfinite(others)
    n = valid.sum()
    full = n*(n-1)//2
    tail = e*full/120.
    unknown = e*(120-full)/120.
    vector = np.zeros((3,3))
    if e>0 and full:
        positive = others[valid&(others>0.)]
        if len(positive):
            center = positive.min()
            avg = np.clip(center+(positive-center).mean(),center,positive.max())
        else:
            avg = 0.
        v = np.stack((others,(others>0.)*e,(others>0.)*avg))
        left,right = PAIRS
        use = valid[left]&valid[right]
        lo = np.minimum(e,np.minimum(v[:,left[use]],v[:,right[use]]))
        hi = np.minimum(e,np.maximum(v[:,left[use]],v[:,right[use]]))
        vector = np.stack((lo.sum(axis=1),(hi-lo).sum(axis=1),(e-hi).sum(axis=1)),axis=1)/120.
    if not np.allclose(vector.sum(axis=1)+unknown,e,atol=1.e-14,rtol=1.e-12):
        raise ValueError('partition')
    return full,unknown,tail,vector.flatten()


def layers(sample):
    who,v,z,k = sample
    excess = np.maximum(0.,z-4.)
    dates,loc = np.unique(v,return_inverse=True)
    by_day = np.full((len(dates),17),np.nan)
    by_day[loc,who] = excess
    if np.isfinite(by_day).sum()!=len(who):
        raise ValueError('duplicate label')
    masses = np.zeros((len(v),12))
    count = np.isfinite(by_day).sum(axis=1)[loc]-1
    masses[:,0] = count*(count-1)//2
    for j in np.flatnonzero(excess>0.):
        n,u,t,values = mark(excess[j],np.delete(by_day[loc[j]],who[j]))
        assert n==masses[j,0]
        masses[j,1:3] = u,t
        masses[j,3:] = values
    return (*sample,masses)


def learn(z,mass,bit,ch):
    n = len(z)
    pos = mass>0.
    k = pos.sum()
    value = mass.sum()
    root = np.sqrt(n)
    prior = np.sqrt(k)
    nx = np.bincount(bit,minlength=2)
    kx = np.bincount(bit[pos],minlength=2)
    rx = np.bincount(bit,weights=mass,minlength=2)
    p = k/n if n else 0.
    m = value/k if k else 0.
    r = (1.+(z-mass).sum())/(n+1.)
    w = (nx+1.)/(n+2.)
    status = ('short' if n<22 else 'empty' if not k else 'all' if k==n
              else 'constant' if nx.min()==0 else 'ok')
    px = (kx+root*p)/(nx+root) if n else np.zeros(2)
    mx = (rx+prior*m)/(kx+prior) if k else np.zeros(2)
    direct = (rx+root*value/n)/(nx+root) if k else np.zeros(2)
    main = {'S':px*mx,'G':px*m,'I':p*mx}[ch]
    alt = p*mx if ch=='G' else px*m
    factors = []
    for a in (main,direct,alt):
        b = a+r
        if not (np.isfinite(b)&(b>0.)).all():
            raise ValueError('level')
        out = b/np.sum(w*b) if status=='ok' else np.ones(2)
        assert abs(np.sum(w*out)-1.)<1.e-12
        factors.append(out)
    stats = dict(status=status,n=n,k=k,total=value,residual=r)
    for j in (0,1):
        for name,arr in zip(('n','k','r','p','m','f','q','o'),(nx,kx,rx,px,mx,*factors)):
            stats[name+str(j)] = arr[j]
    return status,factors,stats


def estimate(archive,names,cut):
    who,v,z,flags,masses = [np.concatenate(a) for a in zip(*archive)]
    if (v>=cut).any() or np.isnat(v).any() or (z<0.).any():
        raise ValueError('history')
    params,rows = {},[]
    for i,name in enumerate(names):
        ids = who==i
        last = str(v[ids].max()) if ids.any() else ''
        for j,s in enumerate(CHANNELS):
            bit = (flags[ids]&BITS[j])>0
            for key,col in zip('RHVT',(3+j,6+j,9+j,2)):
                status,levels,stats = learn(z[ids],masses[ids,col],bit.astype(int),s)
                rows.append(dict(ticker=name,rule=s+key,last=last,**stats))
                params[i,s+key] = status,levels[0]
                if key=='R':
                    for other,mult in zip('QOE',(levels[1],levels[2],levels[0])):
                        params[i,s+other] = status,mult
    return params,rows


def issue(x,xp,b,params,names):
    z = {'B':b,'XP':xp}
    counts = []
    for rule in RULES[2:]:
        j = {'S':0,'G':2,'I':1}[rule[0]]
        flag = x[:,:,0 if rule[1]=='E' else 1,j]
        level = xp.copy()
        for i,name in enumerate(names):
            status,weights = params[i,rule]
            use = flag[:,i]>=0
            level[use,i] *= weights[flag[use,i]]
            changed = np.sum(abs(level[:,i]-xp[:,i])>1.e-14+1.e-10*xp[:,i])
            counts.append(dict(rule=rule,ticker=name,status=status,missing_x=(~use).sum(),
                               active=use.sum() if status=='ok' else 0,different=changed))
        z[rule] = level
    return z,counts
