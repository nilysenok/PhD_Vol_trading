"""Independent frozen-neighbour audit from card K78–80; no author implementation import."""
from pathlib import Path
from functools import lru_cache
import argparse
import importlib.util
import json
import math
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def module(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


state = module('krugi66_71.py', 'independent_states_75')
baseline = module('krugi42_44.py', 'independent_baseline_75')
prev = state.prev
ROOT = Path(__file__).resolve().parents[4]
DOC = ROOT / 'docs/plany/gibrid'
FEATURES = dict(A=['d1', 'd5', 'd22'], B=['d1', 'd5', 'd22', 'm', 'q', 'breadth'],
                C=['d1', 'd5', 'd22', 'am', 'pm', 'down', 'jump_share'])


def remove_splits(frame):
    corp = pd.read_csv(ROOT/'data/corporate_actions.csv', usecols=['ticker', 'date', 'factor', 'status'])
    date = pd.to_datetime(corp.date)
    rows = corp.loc[date.dt.year.lt(2016) & corp.status.eq('applied') & corp.factor.notna() & corp.factor.ne(1)]
    excluded = set(zip(rows.ticker, pd.to_datetime(rows.date)))
    keep = [(t, d) not in excluded for t, d in zip(frame.ticker, frame.tp)]
    return frame.loc[keep].reset_index(drop=True)


@lru_cache(None)
def training(end, h):
    # Existing independent state reconstruction, not the model author's state66.
    return state.training(end, h).loc[lambda p: p.date.ge('2014-01-01')].copy()


def values(frame, columns):
    raw = frame[columns].to_numpy(dtype=float)
    return np.where(np.isfinite(raw), raw, 0.)


class Neighbours:
    def __init__(self, frame, columns, round_n):
        self.columns, self.round_n = columns, round_n
        x = values(frame, columns)
        self.groups = {}
        if round_n != 75:
            self.mean = x.mean(axis=0)
            self.scale = x.std(axis=0, ddof=0)
            self.scale[self.scale == 0] = 1.
        keys = sorted(frame.ticker.unique()) if round_n in (75, 77) else ['ALL']
        for key in keys:
            mask = frame.ticker.eq(key).to_numpy() if key != 'ALL' else np.ones(len(frame), bool)
            xx = x[mask]
            mean = xx.mean(axis=0) if round_n == 75 else self.mean
            scale = xx.std(axis=0, ddof=0) if round_n == 75 else self.scale.copy()
            scale[scale == 0] = 1.
            z = (xx-mean)/scale
            self.groups[key] = (mean, scale, cKDTree(z), z, (frame.y/frame.B).to_numpy()[mask])

    @staticmethod
    def predict_group(group, query, k):
        mean, scale, tree, z, response = group
        q = (query-mean)/scale
        number = min(k, len(z))
        if not number:
            return np.full(len(q), np.nan)
        distances = tree.query(q, k=number, workers=1)[0]
        boundary = distances if number == 1 else distances[:, -1]
        near = tree.query_ball_point(q, boundary+1e-12, workers=1)
        result = np.empty(len(q))
        for i, ids in enumerate(near):
            # Recompute actual Euclidean distances; all ties at boundary remain.
            ix = np.asarray(ids, dtype=int)
            distance = np.sqrt(np.sum((z[ix]-q[i])**2, axis=1))
            ix = ix[distance <= boundary[i]+1e-12]
            result[i] = np.mean(response[ix])
        return result

    def predict(self, frame):
        result = np.full(len(frame), np.nan)
        x = values(frame, self.columns)
        valid = np.isfinite(frame[['B', 'd1', 'd5', 'd22']]).all(axis=1).to_numpy() & frame.B.gt(0).to_numpy()
        if self.round_n == 75:
            for ticker, group in self.groups.items():
                ix = np.flatnonzero(valid & frame.ticker.eq(ticker).to_numpy())
                result[ix] = self.predict_group(group, x[ix], 32)
        elif self.round_n == 76:
            result[valid] = self.predict_group(self.groups['ALL'], x[valid], 128)
        else:
            individual = [self.predict_group(g, x[valid], 8) for g in self.groups.values()]
            result[valid] = np.mean(individual, axis=0)
        return frame.B.to_numpy()*result


def qlike(frame, forecast):
    ratio = frame.y.to_numpy()/forecast
    return float(pd.Series(ratio-1-np.log(ratio)).groupby(frame.ticker.reset_index(drop=True)).mean().mean())


def early_selection(n):
    stored = json.loads((DOC/f'krug_{n}/SELECTION.json').read_text())
    libraries = {}
    for period, year in [('full', 2016), ('T2019', 2018)]:
        totals = dict.fromkeys('ABC', 0.)
        fitted = {}
        for h in (1, 5, 22):
            p = training(f'{year}-12-31', h)
            tr = remove_splits(p.loc[p.tp.dt.year.lt(year)])
            va = p.loc[p.tp.dt.year.eq(year) & p.date.dt.year.eq(year)].reset_index(drop=True)
            assert tr.tp.max() < va.date.min() and va.ticker.nunique() == 17
            for name, columns in FEATURES.items():
                model = Neighbours(tr, columns, n)
                fitted[h, name] = model
                value = qlike(va, model.predict(va))
                row = next(v for v in stored[period]['validation'] if v['h'] == h and v['spec'] == name)
                np.testing.assert_allclose(value, row['m17'], rtol=2e-10, atol=2e-12)
                assert row['n'] == len(va)
                assert row['train'] == len(tr)
                assert pd.Timestamp(row['last_target']) == tr.tp.max()
                assert pd.Timestamp(row['first_origin']) == va.date.min()
                assert row['removed'] == int(p.tp.dt.year.lt(year).sum())-len(tr)
                totals[name] += value
        chosen = next(name for name in 'ABC' if totals[name] <= min(totals.values())+1e-10)
        assert chosen == stored[period]['chosen']
        for name in 'ABC':
            np.testing.assert_allclose(totals[name], stored[period]['totals'][name], rtol=2e-10, atol=2e-12)
        libraries[period] = {h: Neighbours(remove_splits(training('2016-12-31', h)), FEATURES[chosen], n)
                             if period == 'full' else fitted[h, chosen] for h in (1, 5, 22)}
        print(n, period, 'independent validation and frozen selection PASS', flush=True)
    return libraries


def audit(n):
    models = early_selection(n)
    name = f'H{n}_V'
    doc, data = DOC/f'krug_{n}', ROOT/f'data/regen/gl3v_gibrid/krug_{n}'
    rez = pd.read_csv(doc/'REZ.csv').set_index(['h', 'period', 'pravilo'])
    dm = pd.read_csv(doc/'ZNACH.csv').set_index(['h', 'period', 'pravilo'])
    err = pd.read_csv(doc/'RMSE_MAE.csv').set_index(['h', 'period', 'pravilo'])
    annual = pd.read_csv(doc/'PO_GODAM.csv').set_index(['h', 'period', 'pravilo', 'year'])
    papers = pd.read_csv(doc/'PO_BUMAGAM.csv').set_index(['h', 'period', 'pravilo', 'ticker'])
    events, prices = baseline.inputs()
    pvalues, checked, maximum = {}, 0, 0.
    for period, end in [('full', '2025-12-31'), ('T2019', '2019-12-31'), ('extended', '2026-02-03')]:
        raw = state.source(end).loc[lambda p: p.date.ge('2014-01-01')]
        for h in (1, 5, 22):
            p = prev.source(period, h)
            base = baseline.forecast(p, h, 44, events, prices)
            x = state.design(raw, p[['ticker', 'date']])
            model = models['T2019' if period == 'T2019' else 'full'][h]
            s = model.predict(x)
            f = (.25*p.f_harj+.75*p.B).to_numpy()
            forecast = base.H44_W75.to_numpy()+.25*(np.where(np.isnan(s), f, s)-f)
            saved = pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            np.testing.assert_array_equal(x.observed, saved.observed)
            assert x.observed.lt(x.date).all()
            np.testing.assert_allclose(s, saved.S, rtol=2e-10, atol=2e-13, equal_nan=True)
            np.testing.assert_allclose(forecast, saved[name], rtol=2e-10, atol=2e-13)
            maximum = max(maximum, float(np.max(abs(forecast-saved[name]))))
            checked += len(p)
            p[name], p['baseline_reference'] = forecast, base.H44_W75
            groups = [(period, p)]+([('full_bez2022', p.loc[p.date.dt.year.ne(2022)])] if period == 'full' else [])
            for label, g in groups:
                key = h, label, name
                value = prev.a.old.qlike(g, name)
                np.testing.assert_allclose(value, rez.loc[key, 'm17'], rtol=2e-10, atol=2e-13)
                np.testing.assert_allclose(value-prev.a.old.qlike(g, 'baseline_reference'), rez.loc[key, 'delta_vs_H44_W75'], rtol=2e-9, atol=2e-13)
                pvalues[key] = prev.a.old.pvalue(g, name, h)
                np.testing.assert_allclose(pvalues[key], dm.loc[key, 'p2'], rtol=2e-8, atol=2e-13)
                np.testing.assert_allclose([np.sqrt(np.mean((g[name]-g.rv)**2)), np.mean(abs(g[name]-g.rv))], err.loc[key, ['rmse', 'mae']], rtol=2e-10, atol=2e-13)
            for t, g in p.groupby('ticker'):
                np.testing.assert_allclose(prev.a.old.qlike(g, name), papers.loc[(h, period, name, t), 'qlike'], rtol=2e-10, atol=2e-13)
            for y, g in p.groupby(p.date.dt.year):
                np.testing.assert_allclose(prev.a.old.qlike(g, name), annual.loc[(h, period, name, y), 'm17'], rtol=2e-10, atol=2e-13)
    for periods, col in [(['full'], 'p2_holm3'), (['extended'], 'p2_holm3'), (['full', 'T2019', 'full_bez2022'], 'p2_holm9')]:
        keys = [(h, p, name) for p in periods for h in (1, 5, 22)]
        np.testing.assert_allclose(prev.a.old.holm([pvalues[k] for k in keys]), [dm.loc[k, col] for k in keys], rtol=2e-8, atol=2e-13)
    assert len(pd.read_csv(doc/f'POPYTKI_k{n}.csv')) == 30
    assert len(pd.read_csv(doc/f'OTKRYTIYA_k{n}.csv')) == 6
    print(n, checked, 'forecasts independently checked; maxdiff', maximum, 'QLIKE/DM/Holm/annual/ticker/RMSE/MAE PASS', flush=True)


def benchmark_tables(n):
    """Independent pairwise DM and multiplicity checks using already verified forecast files."""
    name = f'H{n}_V'
    doc, data = DOC/f'krug_{n}', ROOT/f'data/regen/gl3v_gibrid/krug_{n}'
    table = pd.read_csv(doc/'DM_BENCHMARKS.csv').set_index(['h', 'period', 'benchmark'])
    coverage = pd.read_csv(doc/'COVERAGE.csv').set_index(['h', 'period', 'pravilo'])
    events, prices = baseline.inputs()
    pvalues = {}
    for period in ('full', 'T2019', 'extended'):
        for h in (1, 5, 22):
            saved = pd.read_parquet(data/f'{name}_{period}_h{h}.parquet')
            p = prev.source(period, h)
            np.testing.assert_array_equal(saved[['ticker', 'date', 'tp']].to_numpy(), p[['ticker', 'date', 'tp']].to_numpy())
            reference = baseline.forecast(p, h, 44, events, prices).H44_W75
            row = coverage.loc[(h, period, name)]
            assert row['n'] == len(p)
            assert row['changed'] == int(saved[name].ne(reference).sum())
            if period != 'full':
                continue
            panel = pd.read_parquet(ROOT/f'data/regen/gl3v_gibrid/panel/PANEL_full_h{h}.parquet', columns=['ticker', 'date', 'f_harj', 'f_xgb'])
            # h5's closed component is scored by mean seed losses, not QLIKE(mean forecast).
            suffix = '22k1' if h == 22 else str(h)
            loss_path = ROOT.parent/f'PhD_Vol_trading_gl3v_lgbm/data/regen/gl3v_lgbm/nh/ryady/LGBM_NH_POTERI_full_h{suffix}.parquet'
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


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('rounds', nargs='*', type=int, default=[75, 76, 77])
    parser.add_argument('--selection-only', action='store_true')
    parser.add_argument('--tables-only', action='store_true')
    args = parser.parse_args()
    for number in args.rounds:
        (benchmark_tables if args.tables_only else early_selection if args.selection_only else audit)(number)
