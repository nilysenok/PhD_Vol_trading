"""K588. Exact returns to visited closing levels after a change, without forward fill."""
from hashlib import sha256
from functools import partial,lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd
from . import origin583 as prior, krug564_566 as runner, flow530
from .krug579_581 import K, KEY, ROOT, mass, day, audit, sign, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
EXTRA = (*runner.EXTRA,'BITS.csv')
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
X = dict(zip(K,['return_drop','return_light','new_prices']))
OK = dict.fromkeys(K,'local_ready')
FIELDS = ['total_up',*X.values(),'local_ready']
FEATURES = [*mass.FEATURES,*FIELDS]


def preflight():
    prior.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_revisit585.py'],check=True)


def panels(bars,dates):
    if (bars.timestamp.duplicated().any() or not bars.timestamp.is_monotonic_increasing
            or not dates.is_unique or not dates.is_monotonic_increasing):
        raise ValueError('calendar')
    t = bars.timestamp
    m = (t-t.dt.normalize())/pd.Timedelta(minutes=1)
    take = m.between(600,1100)
    minutes = m[take].to_numpy()
    idx = pd.DatetimeIndex(dates).get_indexer(t[take].dt.normalize())
    if (minutes%10).any() or (idx<0).any():
        raise ValueError('unexpected bar')
    cols = ((minutes-600)/10).astype(int)
    close,volume = bars.loc[take,['close','volume']].to_numpy().T
    if not (np.isfinite(close)&np.isfinite(volume)&(close>0)&(volume>=0)).all():
        raise ValueError('OHLCV')
    c,v = np.full((2,len(dates),51),np.nan)
    c[idx,cols],v[idx,cols] = close,volume
    return c,v


def events(c,v):
    change = np.isfinite(c[:,1:])&np.isfinite(c[:,:-1])&(c[:,1:]!=c[:,:-1])
    move = np.pad(change,((0,0),(1,0)))
    lower = np.tri(c.shape[1],k=-1,dtype=bool)
    match = (c[:,:,None]==c[:,None,:])&lower
    back = move & match.any(axis=2)
    same = (c[1:,:,None]==c[:-1,None,:]).any(axis=2)
    old = (move[1:]&same).sum(1)
    n,r = move.sum(1),back.sum(1)
    vol = np.where(move,v,0.).sum(1)
    mass_back = np.where(back,v,0.).sum(1)
    ok = (n[1:]>=2)&(n[:-1]>=2)&(vol[1:]>0)
    low = np.divide(mass_back,vol,out=np.zeros_like(vol),where=vol>0)<r/np.maximum(n,1)-1.e-12
    return np.column_stack((r[1:]*n[:-1]<r[:-1]*n[1:],low[1:],2*old<n[1:],ok))


def history(raw,bars):
    flags = events(*panels(bars,raw.date))
    full = np.zeros((len(raw)+1,5))
    full[:,:4] = np.nan
    if len(raw)<22:
        return full
    rv = raw.rv.to_numpy(float)
    valid = (rv>0)&np.isfinite(rv)&~(raw.ticker.eq('IRAO')&raw.date.eq(mass.BREAK)).to_numpy()
    ready = np.lib.stride_tricks.sliding_window_view(valid,22).all(1)&flags[20:,3]
    scale = np.rint(np.where(valid,rv,0.)*1.e12)
    if (scale>=2**56).any():
        raise ValueError('unsafe integer')
    w = np.lib.stride_tricks.sliding_window_view(scale.astype(np.int64),22)
    trend = 17*w[:,-5:].sum(1)>5*w[:,:17].sum(1)
    bits = np.column_stack((trend,flags[20:,:3]))
    full[22:,4] = ready
    full[22:,:4] = np.where(ready[:,None],bits,np.nan)
    return full


@lru_cache(None)
def source(end):
    ref = pd.read_csv(ROOT/'g006/personal/INPUT_AUDIT.csv')
    ref = ref[ref.source_id.eq('S02')].set_index(['block','ticker'])
    sums = pd.read_csv(ROOT/'deep_530/sources.csv').set_index(['end','ticker'])
    x = mass.prepare(end)[0]
    bars = {}
    for t in x.ticker.unique():
        obs = flow530.read(t,end,ref)
        row = sums.loc[end,t]
        if len(obs)!=row.rows or audit.digest(obs)!=row.sha256:
            raise ValueError('S02 changed')
        refprice = audit.read(t,end)
        for field in ('timestamp','close'):
            np.testing.assert_array_equal(obs[field].to_numpy(),refprice[field].to_numpy())
        bars[t] = obs
    return bars


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    bars = source(end)
    f = np.empty((len(x),5))
    for t,g in x.groupby('ticker'):
        f[g.index] = history(g,bars[t])[:-1]
    if (f[:,4].astype(bool)&x.B.isna()).any():
        raise ValueError('support')
    x = x.join(pd.DataFrame(f,columns=FIELDS),validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def coded(g,k):
    return g.rename(columns={'total_up':'joint_signed',X[k]:prior.base.X[k]})


def profile(g,k,w,z,level):
    return prior.base.profile(coded(g,k),k,w,z,level)


def forecast(g,s,k,label):
    return prior.base.forecast(coded(g,k),s,k,label)


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def prefixes():
    for year in (2016,2018):
        end = f'{year}-12-31'
        x,z,_ = prepare(end)
        pairs = z[z.date.dt.year.eq(year)&z.tp.dt.year.eq(year)&z.y.gt(0)]
        for t,g in x.groupby('ticker'):
            bars = source(end)[t]
            limits = pairs[pairs.ticker.eq(t)].groupby('h').date.agg(['min','max'])
            for s in pd.DatetimeIndex(limits.values.ravel()).unique():
                early = history(g.loc[g.date.lt(s),KEY+['rv']],bars[bars.timestamp.lt(s)])
                np.testing.assert_array_equal(g.loc[g.date.le(s),FIELDS].to_numpy(),early)


def export_bits(ends,path,check):
    rows = []
    for end in ends:
        x = prepare(end)[0]
        for t,g in x.groupby('ticker'):
            v = g[FIELDS].to_numpy()
            bits = np.where(v[:,4:]>0,v[:,:4],-1).astype(np.int8)
            rows.append(dict(end=end,ticker=t,n=len(g),sha256=sha256(bits.tobytes(order='C')).hexdigest()))
    day.save(path/'BITS.csv',pd.DataFrame(rows).to_csv(index=False),check)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(585,check or all_cuts,585)
    preflight()
    if all_cuts:
        decision = ROOT/'early_585/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_585').mkdir(exist_ok=True)
        dst = ROOT/'deep_585/COEF.csv'
        day.save(dst,runner.coefficients(True,585,trained).to_csv(index=False),check)
        export_bits(audit.ENDS[2:],dst.parent,check)
    else:
        prefixes()
        runner.early(check,585,trained,prepare,SPEC)
        export_bits(audit.ENDS[:2],ROOT/'early_585',check)
