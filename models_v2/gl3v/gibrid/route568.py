"""K571. Completed path outcomes and state-conditional moment estimates."""
import numpy as np
import pandas as pd
from .krug513_515 import BREAK, KEY
from math import fsum

PROBS = ['ps','pk','pn','ts','tk','tn']
COUNTS = ['s_count','k_count','n_count']
WEIGHTS = ['mult','control','direct']


def events(raw):
    if (raw.duplicated(KEY).any() or raw[KEY].isna().any().any()
            or not np.isfinite(raw[['jump','rv']]).all(axis=None)
            or not raw.jump.between(0.,raw.rv).all()):
        raise ValueError('invalid route inputs')
    for _,g in raw.groupby('ticker'):
        if not g.date.is_monotonic_increasing:
            raise ValueError('personal order')
    return raw.jump.gt(0.).astype(float).mask(raw.ticker.eq('IRAO')&raw.date.eq(BREAK))


def states(raw):
    on = events(raw)
    count = on.groupby(raw.date).transform('count')-on.notna().astype(int)
    total = on.groupby(raw.date).transform('sum')-on.fillna(0.)
    m = total/count.where(count>=2)
    prev = on.groupby(raw.ticker).shift()
    before = m.groupby(raw.ticker).shift()
    ok = on.eq(1)&prev.notna()&m.notna()&before.notna()
    value = (2.*prev+m.gt(before).astype(int)).where(ok,-1.)
    return value.groupby(raw.ticker).shift(fill_value=-1.).astype(int)


def labels(raw):
    """Only join to historical training rows. No call from forecasting."""
    on = events(raw)
    pieces = []
    for _,g in raw.groupby('ticker'):
        for h in (1,5,22):
            l = h+1
            if len(g)<l:
                continue
            path = np.lib.stride_tricks.sliding_window_view(on.loc[g.index].to_numpy(),l)
            valid = np.isfinite(path).all(axis=1)
            first = np.where((path==0).any(axis=1),np.argmax(path==0,axis=1)+1,l+1)
            c = np.where(first>l,0,np.where(path[:,-1]==1.,1,2))
            pieces.append(g.iloc[:len(path)][KEY].assign(h=h,tp=g.date.to_numpy()[h:],
                               exit_step=np.where(valid,first,0),route=np.where(valid,c,-1)))
    return pd.concat(pieces,ignore_index=True)


def history(g):
    n = len(g)
    if n<22:
        return n,None,None
    b,y,j = g[['B','y','jump']].to_numpy().T
    if not ((j>=0)&(j<=y)&(b>0)).all():
        raise ValueError('y jump')
    a,d = fsum((y-j)/b),fsum(j/b)
    total = fsum((y-j)/b+j/b)
    share = a/total if total else .5
    scale = (a+22.*share)/(n+22)+(d+22.*(1.-share))/(n+22)
    valid = g.state.ge(0)&g.route.ge(0)
    return n,scale,g.assign(ratio=y/(b*scale)).loc[valid]


def moments(g,l):
    """Disjoint additive counts for the pooled and private histories."""
    c = g.route.to_numpy(int)
    j = g.exit_step.to_numpy(int)
    b = g.state.to_numpy(int)
    r = g.ratio.to_numpy()
    if not (np.isin(b,range(4)).all() and np.isin(c,range(3)).all()
            and ((1<=j)&(j<=l+1)).all() and ((c==0)==(j==l+1)).all()
            and ((c!=1)|(j<l)).all() and np.isfinite(r).all() and (r>=0).all()):
        raise ValueError('path moments')
    def hist(where,n,weights=None):
        return np.bincount(where,weights=weights,minlength=4*n).reshape(4,n)
    return (hist(3*b+c,3),hist(3*b+c,3,r),hist((l+1)*b+j-1,l+1),
            hist((l+1)*b+j-1,l+1,(c!=2).astype(float)))


def smooth(s,n,center):
    return (s+22.*center)/(n+22.)


def formulas(own,donors):
    c,y,e,a = own
    oc,oy,oe,oa = (v.sum(axis=0) for v in own)
    dc,dy,de,da = (v.sum(axis=0) for v in donors)
    def personal(s,n,x,m,prior):
        return smooth(s,n,smooth(x,m,prior))
    size = c.sum(axis=1)
    n,m = oc.sum(),dc.sum()
    active = c[:,:2].sum(axis=1)
    mu = personal(oy,oc,dy,dc,1.)
    ma = personal(oy[:2].sum(),oc[:2].sum(),dy[:2].sum(),dc[:2].sum(),1.)
    level = personal(oy.sum(),n,dy.sum(),m,1.)
    direct = smooth(y.sum(axis=1),size,level)
    overall = personal(oc[:2].sum(),n,dc[:2].sum(),m,.5)
    p = smooth(active,size,overall)
    d = personal(oc[0],oc[:2].sum(),dc[0],dc[:2].sum(),.5)
    share = smooth(c[:,0],active,d)
    def terminal(s):
        return np.column_stack([p*s,p*(1.-s),1.-p])
    basic = terminal(share)
    pooled = terminal(d)
    prior = personal(oe,n,de,m,1./len(oe))
    pi = smooth(e,size[:,None],prior)
    byexit = personal(oa[:-2],oe[:-2],da[:-2],de[:-2],.5)
    anyexit = personal(oa[:-2].sum(),oe[:-2].sum(),da[:-2].sum(),de[:-2].sum(),.5)
    def duration(prob):
        s = pi[:,-1]
        k = (pi[:,:-2]*prob).sum(axis=1)
        return np.column_stack([s,k,1.-s-k])
    finite = duration(byexit)
    flat = duration(anyexit)
    conditional = smooth(y,c,mu)
    union = smooth(y[:,:2].sum(axis=1),active,ma)
    def combine(pr,amt):
        return (pr*amt).sum(axis=1)
    def record(ps,ts,model,control):
        if not np.allclose(ps.sum(axis=1),1.,atol=1.e-12,rtol=0.) or not np.allclose(
                        ts.sum(axis=1),1.,atol=1.e-12,rtol=0.):
            raise ArithmeticError('probabilities')
        table = np.column_stack([ps,ts,model,control,direct])
        if not (np.isfinite(table).all() and (table[:,:6]>=0.).all()
                and (table[:,:6]<=1.).all() and (table[:,6:]>0.).all()):
            raise ArithmeticError('invalid conditional expectation')
        return table
    return {5:record(basic,pooled,combine(basic,mu),combine(pooled,mu)),
            22:record(finite,flat,combine(finite,mu),combine(flat,mu)),
            63:record(basic,basic,combine(basic,conditional),p*union+(1.-p)*conditional[:,2])}


def panel(groups,h):
    data = {t:history(g) for t,g in groups}
    stats = {t:moments(g,h+1) for t,(_,_,g) in data.items() if g is not None and len(g)>=22}
    result = {}
    for t,(n,level,g) in data.items():
        counts = moments(g,h+1)[0] if g is not None else np.zeros((4,3),int)
        formulas_t = None
        if t in stats:
            others = [v for i,v in stats.items() if i!=t]
            sums = tuple(sum((v[k] for v in others),np.zeros_like(x))
                         for k,x in enumerate(stats[t]))
            formulas_t = formulas(stats[t],sums)
        result[t] = n,level,counts,formulas_t
    return result
