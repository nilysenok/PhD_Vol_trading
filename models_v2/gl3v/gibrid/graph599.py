"""К602. Shrinkage of option response by historical exposure and co-exceedances."""
import numpy as np
from . import option597 as o
from .state592 import BREAK

N = 17
RULES = ('B','XP','O','P','I','I0','G','A','A0','D','J','J0','N','AJ')
EPS = 1.e-10


def archive(panel,names,dates,h,histories,x,base):
    y,tp,r = o.labels(histories,panel,names,dates,h)
    valid = (x[:,:,0]==1.)&np.isfinite(r)&np.isfinite(y)&(y>=0)
    valid &= ~((np.array(names)=='IRAO')&(tp==BREAK))
    j,i = np.where(valid)
    return dates[j],tp[j,i],i,x[j,i],y[j,i]/base[j,i]


def normalize(g):
    g = g.copy()
    np.fill_diagonal(g,0.)
    return N*g/g.sum()


def neighbors(a):
    return normalize(np.outer(a,a)+np.outer(1.-a,1.-a))


def edges(s,v,i,x,r):
    n = np.zeros((N,2),int)
    m = np.zeros_like(n)
    def inv(u):
        return u/(1.-abs(u))
    for k,u in enumerate((x[:,11],inv(x[:,11])+inv(x[:,3]))):
        n[:,k] = np.bincount(i[u>EPS],minlength=N)
        m[:,k] = np.bincount(i[(u>EPS)&(x[:,3]<=EPS)],minlength=N)
    g = dict(G=(1.-np.eye(N))/16.)
    g['A'],g['D'] = [neighbors(a) for a in ((11.+m)/(22.+n)).T]
    _,j = np.unique(np.column_stack((s,v)),axis=0,return_inverse=True)
    j = j.ravel()
    hits = np.full((j.max(initial=-1)+1,N),np.nan)
    hits[j,i] = r
    if np.isfinite(hits).sum()!=len(i):
        raise ValueError('duplicate')
    left,right = np.triu_indices(N,1)
    pairs = dict(left=left,right=right)
    a,b = hits[:,left],hits[:,right]
    same = np.isfinite(a)&np.isfinite(b)
    pairs['common'] = same.sum(axis=0)
    for name,threshold in [('J',2.),('N',1.)]:
        joint = ((a>threshold)&(b>threshold)).sum(axis=0)
        union = (same&((a>threshold)|(b>threshold))).sum(axis=0)
        pairs[name+'_both'],pairs[name+'_any'] = joint,union
        raw = np.zeros((N,N))
        raw[left,right] = (1.+joint)/(2.+union)
        g[name] = normalize(raw+raw.T)
    for rule in ('A','J'):
        g[rule+'0'] = np.roll(g[rule],(-1,-1),axis=(0,1))
    g['AJ'] = .5*(g['A']+g['J'])
    for k,value in g.items():
        pairs[k] = value[left,right]
    return g,n,m,pairs


def system(i,z,target,w,active,rule,graph=None):
    free = np.r_[rule!='P',active&(rule!='O')]
    penalty = np.diag(np.r_[22.,np.full(N,22./N)])
    if graph is not None:
        penalty[1:,1:] += 22./N*(np.diag(graph.sum(axis=1))-graph)
    def fn(b):
        shift = (b[0]+b[1:][i])*z
        scaled = target*np.exp(-shift)
        price = np.sum(penalty*b,axis=1)
        obj = np.sum(w*(scaled+shift))+.5*np.sum(b*price)
        a = np.bincount(i,weights=w*z*(1.-scaled),minlength=N)
        grad = np.r_[a.sum(),a]+price
        c = np.bincount(i,weights=w*z*z*scaled,minlength=N)
        curvature = penalty+np.diag(np.r_[c.sum(),c])
        curvature[0,1:] = curvature[1:,0] = c
        return obj,grad[free],curvature[free][:,free]
    return free,fn


def solve(i,z,r,w,active,rule,graph):
    b = np.zeros(N+1)
    free,fn = system(i,z,r,w,active,rule,graph)
    val,g,m = fn(b)
    for _ in range(60):
        norm = np.linalg.norm(g)
        if norm<1.e-11:
            break
        step = np.linalg.solve(m,g)
        for k in range(48):
            scale = .5**k
            candidate = b.copy()
            candidate[free] -= scale*step
            if np.max(abs(candidate))>250.:
                continue
            v,a,l = fn(candidate)
            if (v<=val-1.e-4*scale*np.sum(step*g) or
                (v<=val+1.e-13*max(1.,abs(val)) and np.linalg.norm(a)<norm)):
                b,val,g,m = candidate,v,a,l
                break
        else:
            break
    norm = np.linalg.norm(g)
    if not np.isfinite(norm) or norm>1.e-9:
        raise ArithmeticError(norm)
    return b,norm


def weights(s):
    u,ind,count = np.unique(s,return_inverse=True,return_counts=True)
    return len(u),1./count[ind]


def estimate(blocks,names,cut):
    s,v,i,x,r = [np.concatenate(a) for a in zip(*blocks)]
    if np.any(v>=cut) or np.any(np.isnat(v)) or np.any(v<=s):
        raise ValueError('immature')
    ns,w = weights(s)
    g,n,m,pairs = edges(s,v,i,x,r)
    size = np.bincount(i,minlength=N)
    nonzero = np.bincount(i[abs(x[:,9])>EPS],minlength=N)
    active = (size>=22)&(nonzero>=2)
    rows = []
    params = {}
    for rule in RULES[2:]:
        if rule=='I0':
            beta = params['I'].copy()
            beta[1:] = active*np.roll(beta[1:],-1)
            norm = np.nan
        elif ns<22:
            beta,norm = np.zeros(N+1),np.nan
        else:
            beta,norm = solve(i,x[:,9],r,w,active,rule,g.get(rule))
        params[rule] = beta
        for j,t in enumerate(names):
            rows.append(dict(rule=rule,ticker=t,n=size[j],nonzero=nonzero[j],active=active[j],
                last=str(v[i==j].max()) if size[j] else '',dates=ns,beta=beta[0],b=beta[j+1],
                norm=norm,nA=n[j,0],mA=m[j,0],nD=n[j,1],mD=m[j,1]))
    diag = []
    for k in ('A','J'):
        diag.append(dict(rule=k,edge=np.max(np.sum(abs(g[k]-g['G']),axis=1)),
            span=np.ptp(params[k][1:]),active=active.sum(),delta=np.linalg.norm(params[k][1:]-params['G'][1:])))
    return params,rows,[dict(zip(pairs,values)) for values in zip(*pairs.values())],diag


def issue(x,xp,b,params):
    forecasts = {'B':b,'XP':xp}
    for key in RULES[2:]:
        w = params[key]
        pred = xp*np.exp(x[:,:,9]*(w[0]+w[1:]))
        if not (np.isfinite(pred)&(pred>0.)).all():
            raise ValueError('output')
        forecasts[key] = pred
    return forecasts
