"""K572. Rank agreement measured before the five held-back signal dates."""
import numpy as np
import pandas as pd
from .krug513_515 import BREAK, KEY

COMMON = ['local_n','agreement_gap','first_rate','last_rate','pool_rate']
W = {5:COMMON,22:COMMON+['up_rate','repeat_rate'],
     63:COMMON+['mass_rate','mass_square','mass_gap']}
X = {5:'local_change',22:'isolated_run',63:'local_diffusion'}
T = {k:name+'_mixed' for k,name in X.items()}
OK = {k:'group_ready' for k in X}
COLUMNS = list(dict.fromkeys(c for k in W for c in W[k]+[X[k],T[k],OK[k]]))


def rank(y,target):
    # y axes: request, ticker (lexical), 28 dates of receiver.
    ok = np.isfinite(y).all(axis=2)
    has = ok[:,target].copy()
    ok[:,target] = False
    changes = np.sign(np.diff(y[:,:,:23],axis=2))
    link = changes*changes[:,target:target+1]
    l = link[:,:,:11].sum(axis=2)
    r = link[:,:,11:].sum(axis=2)
    low = np.where(ok,np.minimum(l,r),-100.)
    score = 50*low+np.where(ok,l+r,0.)
    order = np.argsort(-score,axis=1,kind='stable')
    cnt = ok.sum(axis=1)
    ids = np.flatnonzero(has&(cnt>=8))
    first = order[ids,:4]
    last = order[ids[:,None],cnt[ids,None]+np.arange(-4,0)]
    separate = score[ids,first[:,3]]!=score[ids,last[:,0]]
    ids = ids[separate]
    group = np.column_stack([first[separate],last[separate]])
    z = low[ids[:,None],group]
    gap = (z[:,:4].sum(axis=1)-z[:,4:].sum(axis=1))/44.
    return ids,group,cnt[ids]/16.,gap


def contrasts(i,r,x):
    def group(part):
        bits = i[:,part]
        change = (bits[:,:,4].sum(axis=1)-bits[:,:,0].sum(axis=1))/4.
        majority = r[:,part].sum(axis=1)>=3
        a = x[:,part]
        # Fixed pair order, no cancellation from squares of the sum.
        cross = sum(a[:,j]*a[:,k] for j in range(4) for k in range(j+1,4))/6.
        return change,majority,cross
    left,m,xx = group(slice(0,4))
    right,n,yy = group(slice(4,8))
    def streak(q):
        return (q[:,:-1]&q[:,1:]).sum(axis=1)
    return {5:left-right,22:(streak(m&~n)-streak(n&~m))/4.,63:(xx-yy).mean(axis=1)}


def measure(y,j,n,gap):
    i = (j>0.).astype(float)
    r = np.diff(y,axis=2)>0.
    x = j/np.where(y[:,:,1:]>0.,y[:,:,1:],1.)
    axes = (1,2)
    a = dict(local_n=n,agreement_gap=gap,first_rate=i[:,:,0].mean(axis=1),
             last_rate=i[:,:,4].mean(axis=1),pool_rate=i.mean(axis=axes),
             up_rate=r.mean(axis=axes),repeat_rate=(r[:,:,:-1]&r[:,:,1:]).mean(axis=axes),
             mass_rate=x.mean(axis=axes),mass_square=(x*x).mean(axis=axes),
             mass_gap=x[:,:4].mean(axis=axes)-x[:,4:].mean(axis=axes),
             group_ready=np.ones(len(x)))
    def fill(items,signals):
        for k,name in items.items():
            a[name] = signals[k]
    fill(X,contrasts(i,r,x))
    perm = [0,2,4,6,1,3,5,7]
    fill(T,contrasts(i[:,perm],r[:,perm],x[:,perm]))
    return np.column_stack([a[c] for c in COLUMNS])


def features(raw):
    if (raw.duplicated(KEY).any() or raw[KEY].isna().any().any()
            or not raw.index.equals(pd.RangeIndex(len(raw)))
            or not raw.date.dt.normalize().equals(raw.date)
            or not np.isfinite(raw[['rv','jump']]).all(axis=None)
            or not raw.jump.between(0.,raw.rv).all()):
        raise ValueError('local inputs')
    invalid = raw.ticker.eq('IRAO')&raw.date.eq(BREAK)
    levels = raw[KEY].assign(y=raw.rv.mask(invalid),j=raw.jump.mask(invalid))
    y = levels.pivot(index='date',columns='ticker',values='y').sort_index(axis=1)
    j = levels.pivot(index='date',columns='ticker',values='j').reindex(columns=y.columns)
    out = np.zeros((len(raw),len(COLUMNS)))
    for t,b in raw.groupby('ticker'):
        if not b.date.is_monotonic_increasing:
            raise ValueError('calendar')
        if len(b)<28 or len(y.columns)<9:
            continue
        def win(grid,width):
            a = grid.reindex(b.date).to_numpy()
            return np.lib.stride_tricks.sliding_window_view(a,width,axis=0)
        history = win(y,28)
        ids,group,n,gap = rank(history,y.columns.get_loc(t))
        if not len(ids):
            continue
        recent = history[ids[:,None],group,-6:]
        jump = win(j,5)[ids[:,None]+23,group]
        out[b.index[27:][ids]] = measure(recent,jump,n,gap)
    if not np.isfinite(out).all():
        raise ValueError('nonfinite group feature')
    return pd.DataFrame(out,index=raw.index,columns=COLUMNS)
