"""Independent close_RVI provenance check; no project imports or hybrid metrics.
Run from any directory: python3 /absolute/path/to/rvi_g005.py
Only the three named archives and the prior permitted matrix are read.
"""
from datetime import date, datetime, time
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
XG = HERE.parents[3].parent / 'PhD_Vol_trading_gl3v_xgb'
# HERE=repo/docs/plany/gibrid/proverka; parents[3]=repo.
END = pd.Timestamp('2026-02-03')
START = pd.Timestamp('2014-01-01')
MATRIX = XG / 'data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
OLD = XG / 'data/regen/gl3v/XGBTIK/matrica_234.parquet'
DAILY = XG / 'moex_discovery/data/dataset_final/02_external/rv_moex.parquet'
BARS = XG / 'moex_discovery/data/dataset_final/02_external/candles_10m/RVI.parquet'


def checked(path):
    resolved = path.resolve(strict=True)
    assert resolved.is_relative_to(XG.resolve()), (path, resolved)
    return resolved


def normalized_hash(frame):
    return sha256(frame.to_csv(index=False, float_format='%.17g').encode()).hexdigest()


def same(a, b):
    return (np.asarray(a) == np.asarray(b)) | (pd.isna(a) & pd.isna(b))


def backward(calendar, obs, strict=False):
    left = pd.DataFrame({'date': pd.DatetimeIndex(calendar).sort_values()})
    right = obs[['date', 'close']].sort_values('date').copy()
    right['source_date'] = right['date']
    return pd.merge_asof(left, right, on='date', direction='backward',
                         allow_exact_matches=not strict)


def main():
    for path in (MATRIX, OLD, DAILY, BARS):
        checked(path)
    matrix = pq.read_table(MATRIX, columns=['date', 'ticker', 'close_RVI'],
        filters=[('date', '>=', START.to_pydatetime()),
                 ('date', '<=', END.to_pydatetime())]).to_pandas()
    matrix = matrix.sort_values(['date', 'ticker']).reset_index(drop=True)
    daily = pq.read_table(DAILY, columns=['date', 'ticker', 'close', 'source'],
        filters=[('ticker', '=', 'RVI'), ('date', '>=', START.date()),
                 ('date', '<=', END.date())]).to_pandas()
    daily['date'] = pd.to_datetime(daily['date'])
    daily = daily.sort_values('date').reset_index(drop=True)
    bars = pq.read_table(BARS, columns=['begin', 'end', 'close'],
        filters=[('begin', '>=', '2014-01-01'),
                 ('begin', '<=', '2026-02-03 23:59:59')]).to_pandas()
    bars['begin'] = pd.to_datetime(bars['begin'])
    bars['end'] = pd.to_datetime(bars['end'])
    bars = bars.sort_values('begin').reset_index(drop=True)
    bars['date'] = bars['begin'].dt.normalize()
    assert bars['end'].dt.normalize().equals(bars['date'])
    assert not daily['date'].duplicated().any()
    assert matrix.groupby('date')['close_RVI'].nunique().max() == 1
    finite = matrix['close_RVI'].dropna()
    assert np.isfinite(finite).all() and (finite > 0).all()

    # Independently express the published <=18:50 and >=10 bars rule.
    cut = bars[bars['begin'].dt.time <= time(18, 50)]
    grouped = cut.groupby('date')['close'].agg(['last', 'size'])
    eligible = grouped[grouped['size'] >= 10]
    rebuilt = daily.copy()
    replace = rebuilt['source'].ne('filled') & rebuilt['date'].isin(eligible.index)
    rebuilt.loc[replace, 'close'] = rebuilt.loc[replace, 'date'].map(eligible['last'])
    calendar = matrix['date'].drop_duplicates().sort_values()
    reconstructed = backward(calendar, rebuilt)
    actual = matrix.groupby('date')['close_RVI'].first().reindex(calendar)
    equal = same(reconstructed['close'].to_numpy(), actual.to_numpy())
    assert equal.all(), reconstructed.loc[~equal].to_dict('records')

    # Each filled value must have a genuinely earlier observation with same close.
    filled = daily[daily['source'].eq('filled')].copy()
    prior = backward(filled['date'], daily, strict=True)
    assert same(prior['close'].to_numpy(), filled['close'].to_numpy()).all()
    assert (filled['date'] >= bars['date'].min()).all()
    assert (prior['source_date'] < prior['date']).all()
    missing_cut = daily['source'].ne('filled') & ~daily['date'].isin(eligible.index)

    # Non-anticipation of the asof operator, not a full provider pipeline replay.
    mutated = rebuilt.copy()
    pivot = pd.Timestamp('2016-02-26')
    mutated.loc[mutated['date'] > pivot, 'close'] *= 1000
    mutated_map = backward(calendar, mutated)
    past = reconstructed['date'] <= pivot
    assert same(reconstructed.loc[past, 'close'].to_numpy(),
                mutated_map.loc[past, 'close'].to_numpy()).all()
    strict = backward(calendar, rebuilt, strict=True)
    assert (strict['source_date'].dropna() < strict.loc[strict['source_date'].notna(), 'date']).all()
    assert reconstructed.loc[reconstructed['date'] < daily['date'].min(), 'close'].isna().all()

    old = pq.read_table(OLD, columns=['date', 'ticker', 'close_RVI'],
        filters=[('date', '>=', START.to_pydatetime()),
                 ('date', '<=', datetime(2025, 12, 31))]).to_pandas()
    merged = old.merge(matrix, on=['date', 'ticker'], suffixes=('_old', '_new'),
                       how='left', validate='one_to_one', indicator=True)
    assert merged['_merge'].eq('both').all()
    assert same(merged['close_RVI_old'], merged['close_RVI_new']).all()
    result = {
        'status': 'PASS_WITH_LIMITATIONS',
        'script_sha256': sha256(Path(__file__).read_bytes()).hexdigest(),
        'inputs': [str(p) for p in (MATRIX, OLD, DAILY, BARS)],
        'cutoff': str(END.date()),
        'matrix_rows': len(matrix), 'matrix_dates': len(calendar),
        'matrix_initial_nan_rows': int(matrix['close_RVI'].isna().sum()),
        'matrix_used_sha256': normalized_hash(matrix),
        'daily_used_sha256': normalized_hash(daily),
        'bars_used_sha256': normalized_hash(bars),
        'bars_rows': len(bars),
        'daily_source_counts': daily['source'].value_counts().to_dict(),
        'filled_equal_previous': len(filled),
        'filled': [{'date': str(r.date.date()), 'close': float(r.close)}
                   for r in filled.itertuples()],
        'filled_before_first_real': int((filled['date'] < bars['date'].min()).sum()),
        'full_day_fallback_dates': int(missing_cut.sum()),
        'reconstruction_mismatch_dates': int((~equal).sum()),
        'old_matrix_equal_rows': len(old), 'new_matrix_rows': len(matrix) - len(old),
        'future_mutation_past_unchanged': True,
        'strict_source_date_checked': True,
        'limitations': ['Use source_date < forecast_date; full-day fallback exists.',
                        'Provider original vintages and later revisions not certified.',
                        'No other external features, hybrid losses or held-out files read.'],
    }
    out = HERE / 'RVI_G005_CHECK.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('status', 'matrix_dates',
        'reconstruction_mismatch_dates', 'filled_equal_previous',
        'full_day_fallback_dates')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
