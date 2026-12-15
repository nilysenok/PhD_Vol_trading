"""K585. All names queried before s, including names with no realized row on s."""
from functools import lru_cache
import sys
import subprocess
import numpy as np
import pandas as pd

from . import share580 as parts, krug579_581 as base, krug564_566 as runner
from .krug579_581 import FEATURES, KEY, K, ROOT, day, FIELDS, warmup, execute
from .round_batch import guard

SPEC = sys.modules[__name__]
cross_section = True
EXTRA = parts.EXTRA
OBS = ['B',*FIELDS]


def preflight():
    parts.preflight()
    subprocess.run([sys.executable,'-m','pytest','-q','-W','error',
                    'tests/gl3v_gibrid/test_morning582.py'],check=True)


def state(x,daily):
    if x.duplicated(KEY).any() or not x.set_index(KEY).index.is_monotonic_increasing:
        raise ValueError('calendar')
    levels = x.rv.where((x.rv>0)&np.isfinite(x.rv)&~x.broken)
    mean = levels.groupby(x.ticker).transform(lambda g:g.rolling(22).mean())
    return x[KEY].assign(B=mean).join(daily,on=['date','ticker'],validate='one_to_one')


def queries(hist,dates,names):
    when = pd.DatetimeIndex(dates).unique().sort_values()
    tickers = sorted(set(names))
    if len(tickers)!=17 or when.isna().any() or not set(hist.ticker)<=set(tickers):
        raise ValueError('universe')
    frames = []
    for t in tickers:
        g = hist.loc[hist.ticker.eq(t)].reset_index(drop=True)
        if not g.date.is_monotonic_increasing or not g.date.is_unique:
            raise ValueError('order')
        prev = g.date.searchsorted(when,side='left')-1
        z = g.reindex(prev).reset_index(drop=True)
        if not (z.date.isna()|z.date.lt(when)).all():
            raise ValueError('future')
        frames.append(z.rename(columns={'date':'u'}).assign(date=when,ticker=t))
    panel = pd.concat(frames,ignore_index=True)
    panel['ranks_ready'] = panel.ranks_ready.fillna(0.)
    return panel.sort_values(['date','ticker']).reset_index(drop=True)


@lru_cache(None)
def prepare(end):
    x,z,_ = base.prepare(end)
    return x,z,state(x,base.daily(end))


def fit(data,cut):
    return (*base.fit((*data[:2],None),cut),data[2])


@lru_cache(maxsize=60)
def trained(end,cut):
    return fit(prepare(end),cut)


def arms(g,h,params):
    out = pd.DataFrame(index=g.index,columns=[*K,*parts.TAGS['d']],dtype=float)
    for t,block in g.groupby('ticker'):
        s = params[h,t][2][1]
        for k in K:
            for tag,key in (('P',k),('T',f'd{k}')):
                out.loc[block.index,key] = base.forecast(block,s,k,tag)[0]
    return out


def combine(q,h,model,extra=False):
    if q.duplicated(KEY).any() or not q.index.is_unique:
        raise ValueError('duplicate')
    a,params,hist = model
    panel = queries(hist,q.date,a[h].index)
    match = panel.set_index(KEY).reindex(pd.MultiIndex.from_frame(q[KEY]))
    np.testing.assert_allclose(match[OBS],q[OBS],rtol=0.,atol=0.,equal_nan=True)
    return parts.assemble(q,h,a,params,panel,extra,lambda g:arms(g,h,params))


def adjust(q,h,model,extra=False):
    return combine(q,h,model,extra)[:2]


def prefixes():
    for year in (2016,2018):
        end = f'{year}-12-31'
        x,z,hist = prepare(end)
        pairs = z[z.date.dt.year.eq(year)&z.tp.dt.year.eq(year)&z.y.gt(0)]
        names = sorted(x.ticker.unique())
        bars = {t:base.audit.read(t,end) for t in names}
        cuts = pairs.groupby('h').date.agg(['min','max'])
        for s in pd.DatetimeIndex(cuts.values.ravel()).unique():
            prices = {t:b[b.timestamp.lt(s)] for t,b in bars.items()}
            prefix = state(x.loc[x.date.lt(s),KEY+['rv','broken']],base.grid(prices))
            pd.testing.assert_frame_equal(queries(prefix,[s],names),queries(hist,[s],names),
                                          check_exact=True)


if __name__=='__main__':
    check = '--check' in sys.argv
    all_cuts = '--all-cuts' in sys.argv
    guard(582,check or all_cuts,582)
    preflight()
    if all_cuts:
        decision = ROOT/'early_582/DECISION.md'
        if subprocess.check_output(['git','show','HEAD:'+str(decision.relative_to(ROOT.parents[2]))])!=decision.read_bytes():
            raise ValueError('early decision not locked')
        (ROOT/'deep_582').mkdir(exist_ok=True)
        dst = ROOT/'deep_582/COEF.csv'
        day.save(dst,runner.coefficients(True,582,trained).to_csv(index=False),check)
    else:
        prefixes()
        runner.early(check,582,trained,prepare,SPEC)
        dst = ROOT/'early_582/COEF.csv'
        day.save(dst.with_name('interaction.csv'),parts.diagnostics(combine,trained).to_csv(index=False),check)
    if dst.read_bytes()!=dst.parent.with_name(dst.parent.name.replace('582','579')).joinpath('COEF.csv').read_bytes():
        raise ValueError('changed base')
