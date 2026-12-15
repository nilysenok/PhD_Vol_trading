"""К591. Individual session history and donors strictly before a supplied query."""
import numpy as np
import pandas as pd
from functools import lru_cache
from hashlib import sha256

from . import origin583 as prior
from .krug579_581 import KEY,K,mass,audit,day
from .krug564_566 import ROOT

BITS = ['total_up','rise_skew','post_share','donors']
OK = {k:f'ready{k}' for k in K}
FIELDS = [*BITS,*OK.values(),'early5','early22']
FEATURES = [*mass.FEATURES,*FIELDS]


def signs(r,q):
    r,q = list(map(int,r)),list(map(int,q))
    old,new = sum(r[:17]),sum(r[17:])
    if len(r)!=22 or len(q)!=22:
        raise ValueError('window')
    if min(old,new)<=0:
        return np.nan,np.nan,np.nan
    ds = [b-a for a,b in zip(r,r[1:])]
    return (17*new>5*old,sum(d*abs(d) for d in ds)>0,
            sum(q[17:])*old>sum(q[:17])*new)


def completed(raw,bars):
    vals = prior.quantities(raw,bars)
    rv = raw.rv.to_numpy(float)
    valid = (rv>0)&np.isfinite(rv)&~(raw.ticker.eq('IRAO')&raw.date.eq(mass.BREAK)).to_numpy()
    values = np.full((len(raw),5),np.nan)
    for j in range(21,len(raw)):
        part = slice(j-21,j+1)
        if valid[part].all():
            values[j,:3] = signs(vals[part,0],vals[part,2])
            values[j,3:] = rv[j-4:j+1].mean(),rv[part].mean()
    return raw[KEY].assign(**dict(zip([*BITS[:3],'early5','early22'],values.T)))


def requests(hist,dates,names):
    when = pd.DatetimeIndex(dates).unique().sort_values()
    tickers = sorted(set(names))
    if len(tickers)!=17 or when.isna().any() or not set(hist.ticker)<=set(tickers):
        raise ValueError('universe')
    blocks = []
    for t in tickers:
        group = hist.loc[hist.ticker.eq(t)].reset_index(drop=True)
        if not group.date.is_monotonic_increasing or not group.date.is_unique:
            raise ValueError('order')
        prev = group.date.searchsorted(when,side='left')-1
        g = group.reindex(prev).reset_index(drop=True)
        if not (g.date.isna()|g.date.lt(when)).all():
            raise ValueError('lookahead')
        blocks.append(g.assign(ticker=t,date=when))
    x = pd.concat(blocks,ignore_index=True)
    ready = x.total_up.notna()
    all_ok = ready.groupby(x.date).transform('sum').eq(17)
    votes = (x.total_up.eq(1)&x.rise_skew.eq(1)).astype(int)
    peers = votes.groupby(x.date).transform('sum')-votes
    x['donors'] = peers.gt(8).astype(float).where(all_ok)
    for k in K:
        x[OK[k]] = (all_ok if k==63 else ready).astype(float)
    return x[KEY+FIELDS]


@lru_cache(None)
def history(end):
    raw = audit.matrix(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    history = []
    for t,g in raw.groupby('ticker'):
        bars = audit.read(t,end)
        ref = refs.loc[(end,t)]
        if audit.digest(g)!=ref.source_sha or audit.digest(bars)!=ref.sha256:
            raise ValueError('A558 changed')
        history.append(completed(g,bars))
    return raw,pd.concat(history,ignore_index=True)


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    raw,hist = history(end)
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    signals = requests(hist,x.date,x.ticker)
    joined = x[KEY].merge(signals,on=KEY,how='left',validate='one_to_one')
    pd.testing.assert_frame_equal(x[KEY],joined[KEY],check_exact=True)
    if not joined.early22.notna().equals(x.B.notna()):
        raise ValueError('support')
    np.testing.assert_allclose(joined.early22,x.B,rtol=1.e-10,atol=1.e-14)
    x = x.join(joined[FIELDS],validate='one_to_one')
    z = z.merge(joined,on=KEY,how='left',validate='many_to_one')
    return x,z,None


def prefixes():
    for year in (2016,2018):
        end = f'{year}-12-31'
        x,z,_ = prepare(end)
        raw,hist = history(end)
        pairs = z[z.date.dt.year.eq(year)&z.tp.dt.year.eq(year)&z.y.gt(0)]
        limits = pairs.groupby(['ticker','h']).date.agg(['min','max'])
        when = pd.DatetimeIndex(limits.values.ravel()).unique().sort_values()
        blocks = []
        for t,g in raw.groupby('ticker'):
            bars = audit.read(t,end)
            for s in when:
                early = g[g.date.lt(s)].tail(22)
                clipped = bars[bars.timestamp.lt(s)]
                # The last 22 observations require the preceding close for the first return.
                prev = clipped.timestamp.dt.normalize().lt(early.date.iloc[0]).sum()
                b = clipped.iloc[max(0,prev-1):]
                last = completed(early,b).iloc[[-1]]
                blocks.append(last.assign(query=s))
        past = pd.concat(blocks,ignore_index=True)
        check = requests(hist,when,x.ticker)
        for s,g in past.groupby('query'):
            old = requests(g,[s],x.ticker)
            pd.testing.assert_frame_equal(check[check.date.eq(s)].reset_index(drop=True),
                                          old,check_exact=True)


def export_bits(ends,path,check):
    rows = []
    for end in ends:
        x = prepare(end)[0]
        for t,g in x.groupby('ticker'):
            v = g[BITS].fillna(-1.).to_numpy(np.int8)
            rows.append(dict(end=end,ticker=t,n=len(g),sha256=sha256(v.tobytes(order='C')).hexdigest()))
    day.save(path/'BITS.csv',pd.DataFrame(rows).to_csv(index=False),check)
