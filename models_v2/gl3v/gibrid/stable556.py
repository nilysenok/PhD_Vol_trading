"""K559. Response to clock block deletion, peer masks and aligned return cosines."""
from functools import lru_cache
from itertools import combinations
import numpy as np
import pandas as pd
from . import pair555 as pair
from .pair555 import mem, old, KEY

LOCAL = pair.FIELDS[:16]+['reliable','blocks','zz','has_r']
OTHER = ['peer_pct','peer_grid','peer_r']+[f'present_{j}' for j in range(16)]
FIELDS = LOCAL+OTHER+['peer_a','peer_x']
FEATURES = ['B',*mem.mix.edge.COMMON[:3],*FIELDS]


def stability(stock, index, base):
    mask = np.isfinite(stock)
    count = mask.reshape(len(stock),5,10).any(2).mean(1)
    z = np.where(mask,np.maximum(index,0.),0.)
    q = np.where(mask,stock**2,0.)
    concentration = (old.masses(z)[1]**2).sum(1)
    gap = np.zeros(len(stock))
    ok = np.ones(len(stock),bool)
    for k in range(5):
        live = mask.copy()
        live[:,10*k:10*k+10] = False
        sz,u = old.masses(np.where(live,z,0.))
        sq,v = old.masses(np.where(live,q,0.))
        ok &= (live.sum(1)>=2)&(sz>0)&(sq>0)
        gap += (old.order(u,v)-base)**2
    r = np.where(ok,count/(1+gap),0.)
    return np.column_stack((r,count,concentration,r>0))


def cosine(u,v):
    m = np.isfinite(u)&np.isfinite(v)
    a,b = np.where(m,u,0.),np.where(m,v,0.)
    denom = np.sqrt((a*a).sum(1)*(b*b).sum(1))
    return np.divide((a*b).sum(1),denom,out=np.full(len(u),np.nan),
                     where=(m.sum(1)>=2)&(denom>0))


def peers(panel):
    # panel axes are sender, date d and (A, R, |M|/50). Only other names.
    live = np.isfinite(panel).all(2)
    a,r,m = np.where(live[:,:,None],panel,0.).transpose(2,0,1)
    n = live.sum(0)
    return np.column_stack((n/16,m.sum(0)/16,r.sum(0)/16,live.T,
                            a.sum(0)/np.maximum(1,n),(a*r).sum(0)/np.maximum(1,n)))


def align(x,rvi,equities):
    names = sorted(equities)
    if not x.index.is_unique or set(x.ticker.unique())!=set(names) or len(names)!=17:
        raise ValueError('panel')
    dates = pd.Index(sorted(x.date.unique()))
    returns = np.full((17,len(dates),50),np.nan)
    personal = np.full((17,len(dates),len(LOCAL)),np.nan)
    for j,t in enumerate(names):
        g = x.loc[x.ticker.eq(t)].sort_values('date')
        if g.date.duplicated().any():
            raise ValueError('dates')
        pos = dates.get_indexer(g.date)
        changes = old.changes(equities[t].reindex(g.date))
        changes[g.broken.to_numpy()] = np.nan
        returns[j,pos] = changes
        index = old.changes(rvi.reindex(g.date))
        base = pair.profiles(changes[1:],index[1:],index[:-1])[:,:16]
        stats = stability(changes[1:],index[1:],base[:,-1])
        personal[j,pos[1:]] = np.column_stack((base,stats))
    panel = personal[:,:,[LOCAL.index(f) for f in ('lead','reliable','pair_share')]]
    result = pd.DataFrame(np.nan,columns=FIELDS,index=x.index)
    d = pd.Series(pd.NaT,index=x.index,dtype='datetime64[ns]')
    for j,t in enumerate(names):
        g = x.loc[x.ticker.eq(t)].sort_values('date')
        loc = dates.get_indexer(g.date)[:-1]
        other = peers(panel[np.arange(17)!=j])
        result.loc[g.index[1:],FIELDS] = np.column_stack((personal[j,loc],other[loc]))
        d.loc[g.index[1:]] = dates[loc].to_numpy()
    # Row-local cache independent of maturity. Only the intersection of two
    # eligible training sets is ever passed to the slope prior.
    scores = {(names[i],names[j]):cosine(returns[i],returns[j])
              for i,j in combinations(range(17),2)}
    return result.assign(profile_date=d), (dates,scores)


def attach(x,z,rvi,equities):
    features,cache = align(x,rvi,equities)
    x = x.join(features)
    z = z.merge(x[KEY+FIELDS+['profile_date']],on=KEY,how='left',validate='many_to_one')
    return x,z,cache


def proximity(a,b):
    v = np.intersect1d(a,b,assume_unique=True)
    return v


def similar(name,active,indices,cache):
    scores = cache[1]
    halves = {}
    for peer in active:
        if peer==name:
            continue
        ix = proximity(indices[name],indices[peer])
        v = scores[tuple(sorted((name,peer)))][ix]
        v = v[np.isfinite(v)]
        mid = len(v)//2
        if mid>=22:
            halves[peer] = (v[:mid].mean(),v[mid:].mean())
    if not halves:
        return set()
    median = np.median(list(halves.values()),axis=0)
    return {p for p,v in halves.items() if (np.asarray(v)>median).all()}


def prior(slopes,close):
    if not slopes:
        return 0.,0.
    common = np.mean(list(slopes.values()))
    inside = [v for k,v in slopes.items() if k in close]
    outside = [v for k,v in slopes.items() if k not in close]
    if min(len(inside),len(outside))<2:
        return common,common
    return (np.mean(inside)+np.mean(outside))/2,common


def transfer(name,slopes,indices,cache):
    donors = {t:v for t,v in sorted(slopes.items()) if t!=name}
    group = similar(name,donors,indices,cache)
    m,v = prior(donors,group)
    shift = max((abs(prior({k:y for k,y in donors.items() if k!=t},group)[0]-m)
                 for t in donors),default=0.)
    return dict(close=len(group),donors=len(donors),m63=m,v63=v,max_shift=shift)


@lru_cache(None)
def prepare(end):
    x,z,_ = mem.prepare(end)
    rvi,meta = old.rvi470.read(end)
    ref = pd.read_csv(mem.ROOT/'rvi470/INVENTORY.csv').set_index('end').loc[end]
    if ref.sha256!=meta['sha256'] or len(rvi)!=ref.full:
        raise ValueError('RVI snapshot')
    source = pd.read_csv(old.audit.OUT/'sources.csv').set_index(['end','ticker'])
    equities = {}
    for t,g in x.groupby('ticker'):
        bars = old.audit.read(t,end)
        if old.audit.digest(bars)!=source.loc[(end,t),'sha256']:
            raise ValueError('A522 snapshot')
        d = old.audit.decompose(bars)
        if not d.index.equals(pd.Index(g.date)) or old.audit.different(d.total.to_numpy(),g.rv.to_numpy()).any():
            raise ValueError('A522 alignment')
        equities[t] = old.equity_grid(bars)
    return attach(x,z,rvi,equities)
