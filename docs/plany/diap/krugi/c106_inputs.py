"""Pure causal array precomputation; no historical/model/financial reads."""
import numpy as np
import pandas as pd
from c104_patterns import prepare as common_prepare


def prepare(raw, ticker='T'):
    ctx = common_prepare(raw)
    bars, dates = ctx['bars'], ctx['standard'].index
    selected = bars.loc[ctx['standard_mask'] & (bars.vplus.to_numpy() > 0)]
    changes = selected.close.groupby(selected.den).diff().abs()
    sums = changes.groupby(selected.den).sum().reindex(dates, fill_value=0.)
    counts = (selected.groupby('den').size()-1).reindex(dates, fill_value=0)
    paired = selected.groupby('den').cumcount() > 0
    bad = (paired & ~np.isfinite(changes)).groupby(selected.den).any().reindex(dates, fill_value=False)
    denominator = counts.rolling(20, min_periods=20).sum()
    gamma = sums.rolling(20, min_periods=20).sum()/denominator.where(denominator > 0)
    gamma = gamma.mask(bad.astype(int).rolling(20, min_periods=20).max() > 0)
    previous = dates.searchsorted(ctx['days'].index, side='left')-1
    ctx['days']['gamma'] = [gamma.iloc[j] if j >= 0 else np.nan for j in previous]
    ctx['gamma'] = bars.den.map(ctx['days'].gamma).to_numpy()
    ctx['positive_count'] = (bars.vplus > 0).groupby(bars.den).cumsum().to_numpy()
    ctx['ticker'] = str(ticker)
    return ctx


def context_for(raw, context=None, ticker='T'):
    if context is None:
        return prepare(raw, ticker)
    ctx = dict(context)
    ctx.setdefault('ticker', str(ticker))
    bars = ctx['bars']
    if 'positive_count' not in ctx:
        ctx['positive_count'] = (bars.vplus > 0).groupby(bars.den).cumsum().to_numpy()
    if 'gamma' not in ctx:
        ctx['gamma'] = bars.den.map(ctx['days'].gamma).to_numpy()
    return ctx


def ready(day):
    return bool(np.isfinite(day.atr20) and day.atr20 > 0 and
                np.isfinite(day.vol20) and day.vol20 > 0)
