"""Independent portfolio/day metric and admission reducers for C107."""
import math
import numpy as np
import pandas as pd
from c107_independent_book import WINDOW, best5_tables

KEYS = ['sharpe_ew', 'dohodnost_pct', 'ekspoziciya_pct', 'sdelok_vhodov_v_god',
        'prosadka_pct', 'dolya_pribylnyh_dnej_pct']
TARGETS = {'S5': [1.28, 1.8, -1.9, 57.8], 'S6': [2.06, 3.7, -4.7, 61.4]}


def portfolio(days, rates, symbols, window):
    start, end = map(pd.Timestamp, window)
    selected = days.loc[(days['den'] >= start) & (days['den'] <= end) & days['ticker'].isin(symbols)]
    if selected.duplicated(['ticker', 'den']).any():
        raise ValueError('duplicate own financial day')
    calendar = pd.DatetimeIndex(sorted(selected['den'].unique()))
    matrices = {key: selected.pivot(index='den', columns='ticker', values=key)
                .reindex(index=calendar, columns=symbols).fillna(0.).to_numpy(float)
                for key in ('net', 'eksp', 'vhody')}
    gap = np.ones(len(calendar))
    gap[1:] = np.diff(calendar.values).astype('timedelta64[D]').astype(float)
    rf = rates.reindex(calendar).to_numpy(float)/365*gap
    if not np.isfinite(rf).all():
        raise ValueError('missing rate')
    r = matrices['net'].sum(axis=1)/len(symbols)
    exposure = np.minimum(1., matrices['eksp'].sum(axis=1)/len(symbols))
    total = r + (1.-exposure)*rf
    return pd.DataFrame(dict(r=r, total=total, excess=total-rf), index=calendar), matrices


def _sharpe(series, years):
    if len(series) < 2:
        return math.nan
    sd = float(np.std(series['total'], ddof=1))
    return float(series['excess'].mean()*math.sqrt(len(series)/years)/sd) if sd > 1e-12 else 0.


def basic(days, rates, symbols, window):
    years = ((pd.Timestamp(window[1])-pd.Timestamp(window[0])).days+1)/365.25
    rp, m = portfolio(days, rates, symbols, window)
    active = m['eksp'] > 0
    cumulative = np.cumsum(m['net'], axis=0)
    dd = (np.maximum.accumulate(cumulative, axis=0)-cumulative).max(axis=0) if len(rp) else np.full(len(symbols), np.nan)
    wins = ((m['net'] > 0) & active).sum(axis=0)
    positive_days = np.where(active.sum(axis=0)>0, wins/np.maximum(active.sum(axis=0), 1), 0.)
    out = dict(zip(KEYS, [_sharpe(rp, years), float((m['net'].sum(axis=0)/years*100).mean()),
        float((m['eksp'].sum(axis=0)/len(rp)*100).mean()) if len(rp) else math.nan,
        float((m['vhody'].sum(axis=0)/years).mean()), float((-dd*100).mean()),
        float((positive_days*100).mean())]))
    exc = rp['excess'].to_numpy()
    centred = exc-np.mean(exc) if len(exc) else exc
    variance = float(np.mean(centred**2)) if len(exc) else 0.
    skew = float(np.mean(centred**3)/variance**1.5) if len(exc)>=3 and variance>0 else math.nan
    kurtosis = float(np.mean(centred**4)/variance**2) if len(exc)>=3 and variance>0 else math.nan
    daily = _sharpe(rp, len(rp)) if len(rp) else math.nan
    out.update(sharpe_ew_252=daily*math.sqrt(252), sharpe_den=daily, skos=skew,
               kurtosis=kurtosis, n_dnej=len(rp), let=years, vhodov=int(m['vhody'].sum()),
               dnej_v_pozicii=int(active.sum()), bumag_s_vhodami=int((m['vhody'].sum(axis=0)>0).sum()))
    return out, rp


def metrics(market, tables, strategy):
    days, rates, symbols = tables['dni'], market['stavka'], market['bumagi']
    result, rp = basic(days, rates, symbols, WINDOW)
    result['years'] = {}
    for year in range(2015, 2022):
        start, end = pd.Timestamp(year, 1, 1), min(pd.Timestamp(year, 12, 31), WINDOW[1])
        part = rp.loc[(rp.index >= start) & (rp.index <= end)]
        result['years'][str(year)] = _sharpe(part, ((end-start).days+1)/365.25)
    for key, window in [('R1', (WINDOW[0], pd.Timestamp('2018-12-31'))),
                        ('R2', (pd.Timestamp('2019-01-01'), WINDOW[1]))]:
        result[key] = basic(days, rates, symbols, window)[0]['sharpe_ew']
    w5 = best5_tables(days, tables['trades'])
    result['without_best5'] = basic(w5['best5_reduced_days'], rates, symbols, WINDOW)[0]['sharpe_ew']
    result['removed_best5'] = len(w5['best5_selected'])
    keys = ['sharpe_ew', 'dohodnost_pct', 'prosadka_pct', 'dolya_pribylnyh_dnej_pct']
    gaps = {}
    for key, target in zip(keys, TARGETS[strategy]):
        value = result[key]
        gaps[key] = max(0., (abs(value)-abs(target))/abs(target) if key == 'prosadka_pct'
                        else (target-value)/abs(target)) if math.isfinite(value) else math.nan
    result['deviations'] = gaps
    result['mera'] = max(gaps.values()) if all(math.isfinite(v) for v in gaps.values()) else math.nan
    return result


def primary(metrics, control, strategy):
    rules = {'sharpe>=1.5': metrics['sharpe_ew'] >= 1.5,
             'all_years>0': all(math.isfinite(v) and v > 0 for v in metrics['years'].values()),
             'measure<=control': metrics['mera'] <= control['mera'],
             'drawdown>=control': metrics['prosadka_pct'] >= control['prosadka_pct'],
             'without_best5': metrics['without_best5'] >= (.7 if strategy == 'S5' else 1.)}
    return dict(passed=all(rules.values()), conditions=rules,
                not_evaluated_yet=['correlations', 'neighbours', 'random_controls',
                                  'second_parts_full_admission', 'additional12_stocks'])
