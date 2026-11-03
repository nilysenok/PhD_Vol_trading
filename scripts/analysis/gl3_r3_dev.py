"""Round 3 development. No control-period reader; only date<=2021 predicates.

Run: python3 scripts/analysis/gl3_r3_dev.py
Saved forecast evaluations are causally ordered; LOYO is selection, not a
license to train on future years. Output lives separately from current finals.
"""
import os
for _env in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_env] = '2'

import hashlib
import json
import platform
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ftp_stats import qloss

ROOT = Path(__file__).resolve().parents[2]
REG = ROOT / 'data/regen'
OUT = REG / 'gl3_r3/dev'
TABLES = ROOT / 'docs/tables/gl3_r3'
LAST = pd.Timestamp('2021-12-31')
YEARS = (2017, 2018, 2019, 2020, 2021)
K1 = ('K1a_Duan', 'K1b_exp_s2', 'K1c_QLIKE')
CANDIDATES = K1 + ('K2_QLIKE_LGBM', 'K3_inverse252', 'K3_half')
PARAMS = dict(learning_rate=0.03, num_leaves=15, min_data_in_leaf=100,
              lambda_l2=10.0, max_delta_step=1.0, feature_fraction=1.0,
              bagging_fraction=1.0, bagging_freq=0, seed=42,
              num_threads=2, verbosity=-1, deterministic=True, force_col_wise=True)
READS = []


def read_dev(path, columns=None, filters=None):
    """Parquet date predicate BEFORE decoding; log hashes of decoded dev only."""
    path = Path(path)
    assert 'test_locked' not in path.parts
    filt = filters or [('date', '<=', LAST)]
    d = pd.read_parquet(path, columns=columns, filters=filt)
    assert len(d) and pd.to_datetime(d.date).max() <= LAST
    digest = hashlib.sha256(pd.util.hash_pandas_object(d, index=False).values.tobytes()).hexdigest()
    READS.append(dict(path=str(path.relative_to(ROOT)), n=len(d), columns=list(d),
                      max_date=str(d.date.max()), dev_values_sha256=digest))
    return d


def safe_filters(cal, h):
    # Do not decode cached targets at dates whose horizon extends into 2022.
    out = []
    for tk, g in cal.groupby('ticker'):
        end = g[g[f'tend{h}'].notna()].date.max()
        out.append([('ticker', '==', tk), ('date', '<=', end)])
    return out


def feature_frame():
    cfg = json.loads((REG / 'features_pit_v3.config.json').read_text())
    cols = cfg['feature_cols']
    assert not any('target' in c for c in cols)
    a = read_dev(REG / 'features_pit_v3.parquet', ['date', 'ticker'] + cols)
    a = a.sort_values(['ticker', 'date']).reset_index(drop=True)
    assert not a.duplicated(['date', 'ticker']).any()
    for h in (1, 5, 22):
        a[f'tend{h}'] = a.groupby('ticker').date.shift(-h)
    return a, cols


def read_factors_dev(path):
    # Inspect only identifiers first, then skip control rows before decoding Fv.
    meta = pd.read_csv(path, usecols=['seed', 'step'])
    keep = set(meta.index[(meta.seed == 42) & (meta.step <= 6)])
    factors = pd.read_csv(path, usecols=['seed', 'step', 'Fv'],
                          skiprows=lambda i: i > 0 and i-1 not in keep,
                          dtype={'Fv': float})
    assert factors.step.between(1, 6).all() and factors.seed.eq(42).all()
    READS.append(dict(path=str(Path(path).relative_to(ROOT)), n=len(factors), columns=list(factors),
                      max_val_year=int(factors.step.max()+2015),
                      dev_values_sha256=hashlib.sha256(pd.util.hash_pandas_object(factors, index=False).values.tobytes()).hexdigest()))
    return factors


def load_h(a, h):
    filt = safe_filters(a, h)
    e = read_dev(REG / f'vyr/etalon_d0_s2emb_h{h}_val.parquet', filters=filt)
    f = read_dev(REG / f'R2/cache/VYR/F_d0_s2emb_h{h}_s42_val.parquet', filters=filt)
    old = read_dev(REG / f'R2/cache/VYR/F_d0_h{h}_s42_val.parquet', filters=filt)
    keys = ['date', 'ticker', 'step']
    d = e.merge(f[keys + ['rv_actual', 'rv_pred']], on=keys, validate='1:1', suffixes=('', '_f'))
    assert np.allclose(d.rv_actual, d.rv_actual_f, rtol=1e-12, atol=0)
    d = d.merge(old[keys + ['rv_pred']].rename(columns={'rv_pred': 'old_pred'}), on=keys, validate='1:1')
    if h == 22:
        d['raw'] = d.har_raw
        assert np.allclose(d.rv_pred, d.har_corr, rtol=1e-12)
    else:
        p = REG / f'vyr/vyr1/factors_f{h}.csv'
        factors = read_factors_dev(p)
        d['raw'] = d.old_pred / d.step.map(factors.set_index('step').Fv)
    d = d.merge(a[['date', 'ticker', f'tend{h}']], on=['date', 'ticker'], validate='1:1')
    d = d[(d.rv_actual > 1e-12) & d[f'tend{h}'].notna()].copy()
    assert d.year.between(2016, 2021).all()
    assert d[f'tend{h}'].max() <= LAST
    assert d.ticker.nunique() == 17
    return d.sort_values(['date', 'ticker']).reset_index(drop=True)


def k1_predictions(d, h):
    out = {c: d.raw.to_numpy().copy() for c in K1}
    factors = []
    for year in YEARS:
        tr = d.year.between(max(2016, year - 3), year - 1) & (d[f'tend{h}'] < pd.Timestamp(f'{year}-01-01'))
        te = d.year == year
        ratio = d.loc[tr, 'rv_actual'].values / d.loc[tr, 'raw'].values
        assert len(ratio) >= 30
        duan = float(np.mean(ratio))
        sm = float(np.exp(np.var(np.log(d.loc[tr, 'rv_actual'].values + 1e-10) - np.log(d.loc[tr, 'raw'].values)) / 2))
        for col, fac in zip(K1, (duan, sm, duan)):
            out[col][te] *= fac
            factors.append(dict(h=h, year=year, candidate=col, factor=fac, n=len(ratio),
                                max_target_end=str(d.loc[tr, f'tend{h}'].max())))
    for c, values in out.items():
        d[c] = values
    assert np.array_equal(d[K1[0]], d[K1[2]])
    return d, factors


def qlike_objective(pred, dataset):
    ratio = dataset.get_label()
    u = ratio * np.exp(-pred)
    return 1.0 - u, u


def k2_predictions(d, a, cols, h):
    d = d.merge(a[['date', 'ticker'] + cols], on=['date', 'ticker'], validate='1:1')
    x = d[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    d['K2_QLIKE_LGBM'] = d.har_corr
    training = []
    for year in YEARS:
        tr = (d.year < year) & (d[f'tend{h}'] < pd.Timestamp(f'{year}-01-01'))
        te = d.year == year
        ratio = d.loc[tr, 'rv_actual'].values / d.loc[tr, 'har_corr'].values
        ds = lgb.Dataset(x.loc[tr], label=ratio, free_raw_data=True)
        model = lgb.train({**PARAMS, 'objective': qlike_objective, 'metric': 'None'}, ds, num_boost_round=200)
        z = model.predict(x.loc[te])
        assert np.isfinite(z).all() and (np.abs(z) < 700).all()
        d.loc[te, 'K2_QLIKE_LGBM'] = d.loc[te, 'har_corr'].values * np.exp(z)
        model.save_model(str(OUT / f'K2_h{h}_{year}.txt'))
        training.append(dict(h=h, year=year, n=int(tr.sum()), trees=model.current_iteration(),
                             max_target_end=str(d.loc[tr, f'tend{h}'].max())))
        print(f'h={h} K2 year={year} n={tr.sum()} trees={model.current_iteration()}', flush=True)
    return d.drop(columns=cols), training


def inverse_weights(d, pred, h):
    """Pooled loss ratio on last252 maturity dates, known by forecast date d."""
    z = pd.DataFrame({'date': d[f'tend{h}'],
                      'a': qloss(d.rv_actual.values, d[pred].values),
                      'b': qloss(d.rv_actual.values, d.har_corr.values)})
    calendar = pd.DatetimeIndex(sorted(d.date.unique()))
    hist = z.groupby('date')[['a', 'b']].mean().reindex(calendar)
    hist = hist.rolling(252, min_periods=1).mean()
    w = (hist.b / (hist.a + hist.b)).fillna(0.5)
    return d.date.map(w).values


def qyears(d, cols):
    return pd.DataFrame({c: d.assign(_q=qloss(d.rv_actual.values, d[c].values)).groupby('year')._q.mean().reindex(YEARS) for c in cols})


def winner_on(q, years, candidates):
    return min(candidates, key=lambda c: (float(q.loc[list(years), c].mean()), CANDIDATES.index(c)))


def combinations(d, h):
    q = qyears(d, K1)
    picks = {}
    for y in YEARS:
        pick = winner_on(q, [v for v in YEARS if v != y], K1)
        picks[y] = pick
        m = d.year == y
        w = inverse_weights(d, pick, h)
        d.loc[m, 'K3_inverse252'] = w[m] * d.loc[m, pick] + (1-w[m]) * d.loc[m, 'har_corr']
        d.loc[m, 'K3_half'] = (d.loc[m, pick] + d.loc[m, 'har_corr']) / 2
    best = winner_on(q, YEARS, K1)
    w = inverse_weights(d, best, h)
    # Full-dev fitted K3 recipe: freeze this source for control, report separately.
    d['K3_inverse252_full'] = w * d[best] + (1-w) * d.har_corr
    d['K3_half_full'] = (d[best] + d.har_corr) / 2
    return d, picks, best


def main():
    start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)
    a, cols = feature_frame()
    records, folds, factors, training, winners = [], [], [], [], {}
    for h in (1, 5, 22):
        d = load_h(a, h)
        d, fs = k1_predictions(d, h)
        factors.extend(fs)
        d, ts = k2_predictions(d, a, cols, h)
        training.extend(ts)
        d, picks, best_k1 = combinations(d, h)
        q = qyears(d, ['rv_pred', 'har_raw', 'har_corr'] + list(CANDIDATES))
        for c in q:
            records.append(dict(h=h, candidate=c, **{str(y): float(q.loc[y, c]) for y in YEARS},
                                mean_QLIKE=float(q[c].mean()), years_better_b=int((q[c] < q.har_corr).sum())))
        for y in YEARS:
            # Nested selection of K3 source must also exclude the outer year
            # when evaluating each inner source. Enumerate the two unique K1s.
            train_years = [v for v in YEARS if v != y]
            inner = q.copy()
            for z in train_years:
                pick = winner_on(q, [v for v in train_years if v != z], K1)
                mz = d.year == z
                wz = inverse_weights(d, pick, h)
                for cc, pp in [('K3_inverse252', wz[mz] * d.loc[mz, pick] + (1-wz[mz]) * d.loc[mz, 'har_corr']),
                               ('K3_half', (d.loc[mz, pick] + d.loc[mz, 'har_corr']) / 2)]:
                    inner.loc[z, cc] = qloss(d.loc[mz, 'rv_actual'].values, np.asarray(pp)).mean()
            chosen = winner_on(inner, train_years, CANDIDATES)
            folds.append(dict(h=h, held_year=y, chosen=chosen, K3_K1=picks[y],
                              QLIKE=float(q.loc[y, chosen]), HAR_b=float(q.loc[y, 'har_corr']),
                              better_b=bool(q.loc[y, chosen] < q.loc[y, 'har_corr'])))
        chosen = winner_on(q, YEARS, CANDIDATES)
        nwin = int((q[chosen] < q.har_corr).sum())
        nested = [r for r in folds if r['h'] == h]
        # Gate: nominated candidate must win at least three LOYO year scores.
        nested_wins = sum(r['better_b'] for r in nested)
        admitted = nwin >= 3
        winners[h] = dict(candidate=chosen, K3_source_full_dev=best_k1, years_better_b=nwin,
                          LOYO_years_better_b=nested_wins, LOYO_mean=float(np.mean([r['QLIKE'] for r in nested])),
                          admitted=admitted, status='admitted' if admitted else 'closed_dev',
                          mean_QLIKE=float(q[chosen].mean()), HAR_b_mean=float(q.har_corr.mean()))
        d.to_parquet(OUT / f'predictions_h{h}.parquet', index=False)
    pd.DataFrame(records).to_csv(TABLES / 'dev_candidates.csv', index=False)
    pd.DataFrame(folds).to_csv(TABLES / 'dev_loyo.csv', index=False)
    pd.DataFrame(factors).to_csv(TABLES / 'dev_factors.csv', index=False)
    pd.DataFrame(training).to_csv(TABLES / 'dev_training.csv', index=False)
    payload = dict(winners=winners, lightgbm_params=PARAMS, ntrees=200, feature_cols=cols,
                   reads=READS, machine=platform.platform(), lightgbm=lgb.__version__,
                   seconds=time.time()-start, logical_candidates=18, unique_candidates=15,
                   K2_fits=len(training), control_read=False)
    (TABLES / 'dev_manifest.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    print(json.dumps(winners, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
