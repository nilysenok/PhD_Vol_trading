"""К638. Decompose a conditional mean ratio into event risk and severity."""
import numpy as np
from .queue634 import train, history, align, DATES, OTHER, PARENTS, admissible

CHANNELS = 'PIB'
MODES = 'RLEGUC'
MODELS = tuple(k+j for k in CHANNELS for j in MODES)
RULES = PARENTS+MODELS
PAIRS = [(k+'R',b) for k in CHANNELS for b in ['XP']+[k+s for s in 'LEGUC']]


def concentrated(a):
    rows = np.arange(len(a))
    idx = np.argmax(a,axis=1)
    rest = a.copy()
    rest[rows,idx] = 0.
    return a[rows,idx]>rest.sum(axis=1)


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
    other = last[:,None],OTHER[i]
    x[a,i,2:] = np.column_stack((big[other].any(axis=1),big[last,i],
                                 hit[last,i],hit[last,(i+1)%17],
                                 concentrated(jump[other]),concentrated(y[other])))
    stats = dict(origins=limit,first=len(np.unique(one[:limit])),active=len(i))
    stats.update({k:int(x[:,:,2+2*t].sum()) for t,k in enumerate(CHANNELS)})
    return x,dates,stats


def records(w,parts,event):
    pi = (.5+np.sum(w[event]))/(1.+w.sum())
    z = parts[:,2]
    r = np.column_stack((~event,event,z*(~event),z*event,z))
    return np.array([1.-pi,pi,1.-pi,pi,1.]),r


def law(w,ids,r,prior):
    total = np.sum(w[:,None]*r,axis=0)
    market = (22.*prior+total)/(22.+w.sum())
    m = np.bincount(ids,weights=w,minlength=17)
    sums = np.column_stack([np.bincount(ids,weights=w*t,minlength=17) for t in r.T])
    local = (22.*market+sums)/(22.+m[:,None])
    a = np.stack((np.broadcast_to(market,local.shape),local),axis=1)
    if not (np.isfinite(a)&(a>0.)).all():
        raise ArithmeticError('law')
    np.testing.assert_allclose(a[:,:,:2].sum(axis=2),1.,atol=1.e-11,rtol=1.e-10)
    p = a[:,:,1]
    d0,d1 = a[:,:,2]/a[:,:,0],a[:,:,3]/p
    reconstructed = mean(p,d0,d1)
    np.testing.assert_allclose(reconstructed,a[:,:,4],atol=1.e-11,rtol=1.e-10)
    return np.stack((p,d0,d1,a[:,:,4],abs(reconstructed-a[:,:,4])),axis=2)


def mean(p,d0,d1):
    return (1.-p)*d0+p*d1


def estimates(w,ids,r,prior,params,key):
    t = law(w,ids,r,prior)
    big = r[:,1]>0.
    count = np.bincount(ids[big],minlength=17)
    mass = np.bincount(ids,weights=w,minlength=17)
    for i in range(17):
        row = dict(**key,idx=i,nG=count.sum(),nU=count[i],wG=w.sum(),wU=mass[i])
        for j,label in enumerate('GU'):
            for q,name in enumerate(['p','m0','m1','direct','gap']):
                row[name+label] = t[i,j,q]
        params.append(row)
    return t


def factors(k,base,cond):
    def ratio(a,b,prob,size):
        p = base[:,a,0]
        m0,m1 = base[:,b,1],base[:,b,2]
        n = mean(cond[:,a,0] if prob else p,m0,cond[:,b,2] if size else m1)
        return n/mean(p,m0,m1),n
    pair = {'P':(0,0),'I':(1,1),'B':(0,1)}[k]
    r,e = ratio(*pair,k!='I',k!='P')
    c,_ = ratio(*pair[::-1],k!='P',k!='I')
    direct = cond[:,:,3]/base[:,:,3]
    return dict(R=r,E=e,C=c,G=direct[:,0],U=direct[:,1])


def state(x,k,u):
    return x[...,2+2*CHANNELS.index(k)+(u=='L')].astype(int)


def apply(archive,cut,x,base,control=None):
    pred = dict(base)
    params = []
    n,last,w,ids,xx,r,big = history(archive,cut)
    prior,obs = records(w,r,big)
    common = dict(active_days=n,last=last,pi=prior[1])
    overall = estimates(w,ids,obs,prior,params,dict(**common,signal='all',kind='all',state=-1))
    laws = dict(all=overall)
    for k in CHANNELS:
        tables = {}
        for u in 'RL':
            z = state(xx,k,u)
            for value in (0,1):
                use = z==value
                key = dict(**common,signal=k,kind=u,state=value)
                t = estimates(w[use],ids[use],obs[use],prior,params,key)
                if u=='R':
                    laws[k,value] = t
                for mode,a in factors(k,overall,t).items():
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
    return pred,params,x,laws


def diagnostics(names,x,y,tp,f,axis,rv,jump,laws):
    a,i = np.where(np.isfinite(y)&(y>0.))
    days = axis.searchsorted(tp[a,i])
    if not np.array_equal(axis[days],tp[a,i]) or not np.array_equal(rv[days,i],y[a,i]):
        raise ValueError('fact')
    gap = jump[days,i]
    if not ((gap>=0.)&(gap<=y[a,i])).all():
        raise ValueError('gap')
    event = 2.*gap>y[a,i]
    r = y[a,i]/f[a,i]
    cells,errors = [],[]
    for k in CHANNELS:
        keys = 2*i+state(x,k,'R')[a,i]
        def sums(vals):
            return np.bincount(keys,weights=vals,minlength=34)
        count = np.bincount(keys,minlength=34)
        hits = np.bincount(keys[event],minlength=34)
        yes,no = sums(r*event),sums(r*(~event))
        for t in range(34):
            cells.append(dict(signal=k,ticker=names[t//2],state=t%2,n=count[t],
                              events=hits[t],z1=yes[t],z0=no[t]))
        values = [np.repeat(laws['all'],2,axis=0),
                  np.stack([laws[k,j] for j in (0,1)],axis=1).reshape(34,2,5)]
        for kind,b in zip(['all','state'],values):
            for j,label in enumerate('GU'):
                p,m1 = b[:,j,0],b[:,j,2]
                prob = np.sum(hits*(1.-p)**2+(count-hits)*p**2)/len(a)
                size = np.sum(abs(yes-hits*m1))/hits.sum() if hits.sum() else np.nan
                errors.append(dict(signal=k,kind=kind,level=label,brier=prob,severity=size))
    return cells,errors
