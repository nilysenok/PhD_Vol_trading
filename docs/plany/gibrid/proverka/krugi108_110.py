"""Independent K111–113 reconstruction. No author calculation module imported.
Before clearance run only synthetic tests; audit() opens results and metrics.
"""
from pathlib import Path
from functools import lru_cache
import importlib.util
import datetime as dt
import math
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

spec = importlib.util.spec_from_file_location('checked105', Path(__file__).with_name('krugi105_107.py'))
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
prev, lead, ROOT, inputs = old.prev, old.lead, old.ROOT, old.inputs
RULES = {n: ('N5', 'N22', 'N63') for n in (108, 109, 110)}
ENDS = {'full': '2025-12-31', 'T2019': '2019-12-31', 'extended': '2026-02-03'}
BARS = Path(__file__).resolve().parents[4].parent / 'PhD_Vol_trading_gl3v_xgb/moex_discovery/data/dataset_final/02_external/candles_10m/RVI.parquet'
DATA = Path(__file__).resolve().parents[4] / 'data/regen/gl3v_gibrid'


def daily_statistics(raw):
    """Use completed same-day bars; exclude end==18:30 and begin<10:00."""
    b = raw[['begin', 'end', 'close']].copy()
    b['begin'] = pd.to_datetime(b['begin'])
    b['end'] = pd.to_datetime(b['end'])
    assert not b['begin'].duplicated().any(), 'Duplicate begin'
    assert (b['end'] >= b['begin']).all(), 'Negative duration'
    assert np.isfinite(b['close']).all() and b['close'].gt(0).all(), 'Bad close'
    selected = (b['begin'].dt.time >= dt.time(10)) & (b['end'].dt.time < dt.time(18, 30))
    selected &= b['begin'].dt.normalize().eq(b['end'].dt.normalize())
    b = b.loc[selected].sort_values('begin')
    b['date'] = b['begin'].dt.normalize()
    rows = []
    for date, g in b.groupby('date', sort=True):
        if len(g) < 10:
            continue
        values = g['close'].to_numpy()
        rows.append((date, values[-1], np.median(values), np.median(values[:5]), g['end'].iloc[-1]))
    return pd.DataFrame(rows, columns=['date', 'r', 'v', 'e', 'observed']).set_index('date')


def multipliers(dates, daily, n, window):
    """Previous available date controls staleness; missing today is neutral."""
    if n == 108:
        measure = daily.r
    elif n == 109:
        measure = daily.r / daily.e
    else:
        measure = daily.r / daily.v
    index = daily.index
    result, cache = [], {}
    for date in dates:
        if date not in cache:
            pos = index.searchsorted(date, side='left')
            value = 1.
            if date in index and pos >= window and (date - index[pos - 1]).days <= 7:
                current = float(measure.loc[date])
                historical = float(np.median(measure.iloc[pos-window:pos]))
                if n == 108:
                    value = np.sqrt(current / historical)
                elif n == 109:
                    value = current / historical
                else:
                    value = historical / current
            cache[date] = value
        result.append(cache[date])
    return np.asarray(result)


@lru_cache(None)
def observed(period):
    end = ENDS[period]
    assert BARS.resolve().is_relative_to(BARS.parents[5].resolve())
    raw = pq.read_table(BARS, columns=['begin', 'end', 'close'], filters=[
        ('begin', '>=', '2014-01-01'), ('begin', '<=', end + ' 23:59:59')]).to_pandas()
    return daily_statistics(raw)


@lru_cache(None)
def support(period, h):
    """Only previously independently checked forecasts 105–107, fixed mean."""
    merged = None
    columns = []
    for n in (105, 106, 107):
        for rule in ('L1', 'L2', 'L5'):
            name = f'H{n}_{rule}'
            frame = pd.read_parquet(DATA / f'krug_{n}/{name}_{period}_h{h}.parquet',
                                    columns=['ticker', 'date', 'tp', 'rv', name])
            if merged is None:
                merged = frame.copy()
            else:
                pd.testing.assert_frame_equal(merged[['ticker', 'date', 'tp', 'rv']],
                    frame[['ticker', 'date', 'tp', 'rv']], check_exact=True)
                merged[name] = frame[name].to_numpy()
            columns.append(name)
    merged['P'] = merged[columns].mean(axis=1)
    return merged[['ticker', 'date', 'tp', 'rv', 'P']]


def forecasts(rows, h, n, events, prices):
    baseline = lead.status.forecast(rows, h, 44, events, prices)
    p = rows.copy().reset_index(drop=True)
    p['baseline'] = .25 * p.f_harj + .75 * p.B
    p['baseline_reference'] = baseline.H44_W75
    period = rows.period_tag.iloc[0]
    source = support(period, h)
    pd.testing.assert_frame_equal(p[['ticker', 'date', 'tp', 'rv']],
        source[['ticker', 'date', 'tp', 'rv']], check_exact=True)
    p['P'] = source.P.to_numpy()
    p['observed'] = p.date.map(observed(period).observed)
    out = {}
    for rule in RULES[n]:
        value = p.copy()
        value['M'] = multipliers(p.date, observed(period), n, int(rule[1:]))
        value[f'H{n}_{rule}'] = value.P * value.M
        out[rule] = value
    return out


def audit(n):
    events,prices=inputs();root=ROOT/f'krug_{n}';data=Path('data/regen/gl3v_gibrid')/f'krug_{n}'
    rez=pd.read_csv(root/'REZ.csv').set_index(['h','period','pravilo'])
    dm=pd.read_csv(root/'ZNACH.csv').set_index(['h','period','pravilo'])
    err=pd.read_csv(root/'RMSE_MAE.csv').set_index(['h','period','pravilo'])
    cover=pd.read_csv(root/'COVERAGE.csv').set_index(['h','period','pravilo'])
    papers=pd.read_csv(root/'PO_BUMAGAM.csv').set_index(['h','period','pravilo','ticker'])
    annual=pd.read_csv(root/'PO_GODAM.csv').set_index(['h','period','pravilo','year'])
    pvalues={};checked=0;maximum=0.
    for h in (1,5,22):
        for period in ('full','T2019','extended'):
            raw=prev.source(period,h).assign(period_tag=period);p_all=forecasts(raw,h,n,events,prices)
            for rule in RULES[n]:
                p=p_all[rule];name=f'H{n}_{rule}';saved=pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
                for col in (name,'baseline','baseline_reference','P','M'):
                    np.testing.assert_allclose(p[col],saved[col],rtol=1e-12,atol=1e-14)
                    maximum=max(maximum,float(np.nanmax(abs(p[col]-saved[col]))));checked+=len(p)
                np.testing.assert_array_equal(p.observed.to_numpy(), saved.observed.to_numpy())
                assert cover.loc[(h,period,name),'n'] == len(p)
                assert cover.loc[(h,period,name),'changed']==saved[name].ne(saved.baseline_reference).sum()
                for label,g in [(period,p)]+([('full_bez2022',p.loc[p.date.dt.year.ne(2022)])] if period=='full' else []):
                    key=(h,label,name)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name),rez.loc[key,'m17'],rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(prev.a.old.qlike(g,name)-prev.a.old.qlike(g,'baseline_reference'),rez.loc[key,'delta_vs_H44_W75'],rtol=1e-10,atol=1e-14)
                    pvalues[key]=prev.a.old.pvalue(g,name,h)
                    np.testing.assert_allclose(pvalues[key],dm.loc[key,'p2'],rtol=1e-10,atol=1e-14)
                    np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)),np.mean(abs(g[name]-g.rv))],err.loc[key,['rmse','mae']],rtol=1e-12,atol=1e-14)
                for ticker,g in p.groupby('ticker'):np.testing.assert_allclose(prev.a.old.qlike(g,name),papers.loc[(h,period,name,ticker),'qlike'],rtol=1e-12,atol=1e-14)
                for year,g in p.groupby(p.date.dt.year):np.testing.assert_allclose(prev.a.old.qlike(g,name),annual.loc[(h,period,name,year),'m17'],rtol=1e-12,atol=1e-14)
    for rule in RULES[n]:
        name=f'H{n}_{rule}'
        for periods,col in [(['full'],'p2_holm3'),(['extended'],'p2_holm3'),(['full','T2019','full_bez2022'],'p2_holm9')]:
            keys=[(h,p,name) for p in periods for h in (1,5,22)]
            np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]),[dm.loc[k,col] for k in keys],rtol=1e-10,atol=1e-14)
    lead.audit_registry(n)
    print(n,checked,'forecast/input/addition comparisons; maximum',maximum,'QLIKE/DM/Holm/metrics/coverage: PASS')


def benchmark_tables(n, rule):
    """Independent pairwise DM and multiplicity checks using already verified forecast files."""
    name = f'H{n}_{rule}'
    doc, data = ROOT/f'krug_{n}', DATA/f'krug_{n}'
    table = pd.read_csv(doc/'DM_BENCHMARKS.csv'); table = table.loc[table.pravilo.eq(name)].set_index(['h', 'period', 'benchmark'])
    coverage = pd.read_csv(doc/'COVERAGE.csv').set_index(['h', 'period', 'pravilo'])
    events, prices = inputs()
    pvalues = {}
    for period in ('full', 'T2019', 'extended'):
        for h in (1, 5, 22):
            saved = pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            p = prev.source(period, h)
            np.testing.assert_array_equal(saved[['ticker', 'date', 'tp']].to_numpy(), p[['ticker', 'date', 'tp']].to_numpy())
            reference = lead.status.forecast(p, h, 44, events, prices).H44_W75
            row = coverage.loc[(h, period, name)]
            assert row['n'] == len(p)
            assert row['changed'] == int(saved[name].ne(reference).sum())
            if period != 'full':
                continue
            panel = pd.read_parquet(DATA/f'panel/PANEL_full_h{h}.parquet', columns=['ticker', 'date', 'f_harj', 'f_xgb'])
            # h5's closed component is scored by mean seed losses, not QLIKE(mean forecast).
            suffix = '22k1' if h == 22 else str(h)
            loss_path = DATA.parents[2].parent/f'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h{suffix}.parquet'
            losses = pd.read_parquet(loss_path, columns=['ticker', 'date', 'loss']).rename(columns={'loss': 'lgbm_loss'})
            if h == 5:
                seeds = pd.read_parquet(loss_path.with_name('LGBM_NH_ZERNA_full_h5.parquet'))
                seeds = seeds.loc[seeds.rv.gt(0)].copy()
                assert set(seeds.seed.unique()) == {42, 43, 44}
                ratio = seeds.rv/seeds.f
                seeds['independent_seed_loss'] = ratio-1-np.log(ratio)
                grouped = seeds.groupby(['ticker', 'date']).agg(independent_seed_loss=('independent_seed_loss', 'mean'), seed_count=('seed', 'size')).reset_index()
                assert grouped.seed_count.eq(3).all()
                paired = losses.merge(grouped, on=['ticker', 'date'], validate='one_to_one')
                np.testing.assert_allclose(paired.lgbm_loss, paired.independent_seed_loss, rtol=2e-12, atol=2e-13)
            panel = panel.merge(losses, on=['ticker', 'date'], validate='one_to_one')
            aligned = saved[['ticker', 'date', 'rv', name]].merge(panel, on=['ticker', 'date'], validate='one_to_one')
            for label, frame in [('full', aligned), ('full_bez2022', aligned.loc[aligned.date.dt.year.ne(2022)])]:
                for model in ('harj', 'xgb', 'lgbm'):
                    payload = frame.copy()
                    ratio = payload.rv/payload[name]
                    hybrid_loss = ratio-1-np.log(ratio)
                    if model == 'lgbm':
                        component_loss = payload.lgbm_loss
                    else:
                        ratio = payload.rv/payload[f'f_{model}']
                        component_loss = ratio-1-np.log(ratio)
                    d = (component_loss-hybrid_loss)/(17*payload.groupby('ticker').rv.transform('size'))
                    daily = d.groupby(payload.date).sum().to_numpy()
                    number = len(daily)
                    lag = max(h-1, int(4*(number/100)**(2/9)))
                    center = daily-daily.mean()
                    covariance = [np.dot(center[k:], center[:number-k])/number for k in range(lag+1)]
                    variance = covariance[0]+2*sum((1-k/(lag+1))*covariance[k] for k in range(1, lag+1))
                    statistic = daily.mean()/math.sqrt(variance/number)
                    pvalue = math.erfc(abs(statistic)/math.sqrt(2))
                    key = h, label, model
                    np.testing.assert_allclose(pvalue, table.loc[key, 'p2'], rtol=2e-8, atol=2e-13, err_msg=str(key))
                    np.testing.assert_allclose(statistic, table.loc[key, 'dm'], rtol=2e-8, atol=2e-12)
                    assert number == table.loc[key, 'T'] and lag == table.loc[key, 'lag']
                    pvalues[key] = pvalue
    for period in ('full', 'full_bez2022'):
        keys = [(h, period, model) for h in (1, 5, 22) for model in ('harj', 'xgb', 'lgbm')]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]), [table.loc[k, 'p2_holm9'] for k in keys], rtol=2e-8, atol=2e-13)
        harj = [(h, period, 'harj') for h in (1, 5, 22)]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in harj]), [table.loc[k, 'p2_holm3_harj'] for k in harj], rtol=2e-8, atol=2e-13)
    print(n, 'coverage n/changed and pairwise DM/Holm9/Holm3 against closed three PASS', flush=True)



if __name__=='__main__':
    import sys
    for n in list(map(int,sys.argv[1:])) or [108,109,110]:
        audit(n)
        for rule in RULES[n]:benchmark_tables(n, rule)
