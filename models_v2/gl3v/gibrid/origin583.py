"""K586. Source of the five-session shift against disjoint prior history."""
from functools import lru_cache,partial
import sys
import subprocess
import numpy as np
import pandas as pd
from . import krug579_581 as base, krug564_566 as runner
from .krug579_581 import K, KEY, ROOT, mass, day, audit, sign
from .round_batch import guard

SPEC = sys.modules[__name__]
EXTRA = runner.EXTRA
fit = partial(runner.fit,spec=SPEC)
adjust = partial(runner.adjust,spec=SPEC)
all_forecasts = True
X = dict(zip(K,['continuous_up','after_first_up','updates_up']))
OK = dict.fromkeys(K,'history_ready')
FIELDS = ['total_up',*X.values(),'history_ready']
FEATURES = [*mass.FEATURES,*FIELDS]


def preflight():
    base.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_origin583.py'],check=True)


def quantities(raw,bars):
    ts = bars.timestamp
    p = bars.close.to_numpy(float)
    if (len(p)<2 or ts.isna().any() or ts.duplicated().any() or
            not ts.is_monotonic_increasing or not (np.isfinite(p)&(p>0)).all()):
        raise ValueError('bad observations')
    dates = ts.dt.normalize().to_numpy()[1:]
    start = np.r_[True,dates[1:]!=dates[:-1]]
    if not np.array_equal(dates[start],raw.date.to_numpy()):
        raise ValueError('calendar')
    pos = np.flatnonzero(start)
    steps = np.diff(np.r_[pos,len(dates)])-1
    changes = np.add.reduceat(((p[1:]!=p[:-1])&~start).astype(int),pos)
    pct = np.rint(1.e6*changes/np.maximum(steps,1))
    q = np.log(p[1:]/p[:-1])**2
    q[start] = 0.
    post = np.add.reduceat(q,pos)
    rv = raw.rv.to_numpy()
    c = rv-raw.jump.to_numpy()
    values = np.column_stack((np.rint(1.e12*np.column_stack((rv,c,post))),pct))
    if not (np.isfinite(values)&(values>=0)&(values<2**56)).all():
        raise ValueError('unsafe integer')
    return values.astype(np.int64)


def shifts(v):
    if (v.ndim!=2 or v.shape[1]!=4 or v.dtype!=np.int64 or
            (v<0).any() or (v>=2**56).any()):
        raise ValueError('integer shifts')
    if len(v)<22:
        return np.empty((0,4),dtype=bool)
    windows = np.lib.stride_tricks.sliding_window_view(v,22,axis=0)
    return 17*windows[:,:,-5:].sum(2)>5*windows[:,:,:17].sum(2)


def history(raw,bars):
    values = quantities(raw,bars)
    prior = shifts(values)
    good = raw.rv.gt(0)&~(raw.ticker.eq('IRAO')&raw.date.eq(mass.BREAK))
    out = np.zeros((len(raw)+1,5))
    out[:,:4] = np.nan
    if len(prior):
        ready = np.lib.stride_tricks.sliding_window_view(good.to_numpy(),22).all(1)
        out[22:,4] = ready
        out[22:,:4] = np.where(ready[:,None],prior,np.nan)
    return out


@lru_cache(None)
def prepare(end):
    x,z,_ = mass.prepare(end)
    raw = audit.matrix(end)
    refs = pd.read_csv(audit.OUT/'sources.csv').set_index(['end','ticker'])
    pd.testing.assert_frame_equal(x[KEY+['rv']],raw[KEY+['rv']],check_exact=True)
    signals = np.empty((len(x),5))
    for t,g in raw.groupby('ticker'):
        bars = audit.read(t,end)
        ref = refs.loc[(end,t)]
        if audit.digest(g)!=ref.source_sha or audit.digest(bars)!=ref.sha256:
            raise ValueError('A558 changed')
        signals[g.index] = history(g,bars)[:-1]
    if not np.array_equal(signals[:,4].astype(bool),x.B.notna()):
        raise ValueError('support')
    x = x.join(pd.DataFrame(signals,columns=FIELDS),validate='one_to_one')
    z = z.merge(x[KEY+FIELDS],on=KEY,how='left',validate='many_to_one')
    return x,z,None


def coded(g,k):
    return g.rename(columns={'total_up':'joint_signed',X[k]:base.X[k]})


def profile(g,k,w,z,level):
    return base.profile(coded(g,k),k,w,z,level)


def forecast(g,s,k,label):
    return base.forecast(coded(g,k),s,k,label)


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def prefixes():
    for year in (2016,2018):
        end = f'{year}-12-31'
        x,z,_ = prepare(end)
        raw = audit.matrix(end)
        pairs = z[z.date.dt.year.eq(year)&z.tp.dt.year.eq(year)&z.y.gt(0)]
        for t,g in raw.groupby('ticker'):
            bars = audit.read(t,end)
            limits = pairs[pairs.ticker.eq(t)].groupby('h').date.agg(['min','max'])
            for s in pd.DatetimeIndex(limits.values.ravel()).unique():
                early = history(g[g.date.lt(s)],bars[bars.timestamp.lt(s)])
                ix = g.index[g.date.le(s)]
                np.testing.assert_array_equal(x.loc[ix,FIELDS].to_numpy(),early)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(582,check or all_cuts,583)
    preflight()
    if all_cuts:
        decision = ROOT/'early_583/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_583').mkdir(exist_ok=True)
        dst = ROOT/'deep_583/COEF.csv'
        day.save(dst,runner.coefficients(True,583,trained).to_csv(index=False),check)
    else:
        prefixes()
        runner.early(check,583,trained,prepare,SPEC)
