"""Light saved-book reconciliation. No loader, new positions, signals or models.

P/ST receive only persisted tables. Deviation/measure uses the exact saved
target CSV values, so P.celi() and external market/goal files are not read.
Independent construction of the trading/money oracle belongs to checker.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
WINDOW = (pd.Timestamp('2015-01-01'), pd.Timestamp('2021-12-30'))
SIX = ('sharpe_ew', 'dohodnost_pct', 'ekspoziciya_pct', 'sdelok_vhodov_v_god',
       'prosadka_pct', 'dolya_pribylnyh_dnej_pct')
NEEDED = {'dni', 'trades', 'rate', 'best5_ranking', 'best5_selected', 'best5_reduced_days'}


def helpers():
    folder = str(ROOT/'scripts/diap')
    if folder not in sys.path:
        sys.path.insert(0, folder)
    import c_pokazateli as P
    import c_stress as ST
    return P, ST


def close_number(actual, expected, label):
    if not np.isclose(float(actual), float(expected), rtol=1e-10, atol=1e-10, equal_nan=True):
        raise ValueError(f'Saved monetary scalar mismatch: {label}: {actual} != {expected}')


def compare_days(actual, expected, label):
    keys = ['ticker', 'den']
    actual = actual.sort_values(keys).reset_index(drop=True)
    expected = expected.sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(actual, expected, check_dtype=False,
                                  rtol=1e-10, atol=1e-10, obj=label)


def verify_ranking(tables, stress):
    days, trades = tables['dni'], tables['trades']
    if 'trade_id' not in trades or trades.trade_id.duplicated().any():
        raise ValueError('Missing/duplicate saved trade IDs')
    expected = stress.sdelki_v_okne(trades, WINDOW).sort_values(
        ['rezultat', 'vhod', 'ticker'], ascending=[False, True, True], kind='stable')
    ranked, selected = tables['best5_ranking'], tables['best5_selected']
    if ranked.trade_id.tolist() != expected.trade_id.tolist():
        raise ValueError('Saved best5 complete ranking IDs mismatch')
    reduced, count = stress.bez_luchshih_sdelok(days, trades, WINDOW, .05)
    if selected.trade_id.tolist() != expected.head(count).trade_id.tolist():
        raise ValueError('Saved best5 selected IDs mismatch')
    for label, saved, wanted in (('ranking', ranked, expected),
                                  ('selected', selected, expected.head(count))):
        columns = list(expected.columns)
        pd.testing.assert_frame_equal(saved[columns].reset_index(drop=True),
            wanted[columns].reset_index(drop=True), check_dtype=False,
            rtol=1e-10, atol=1e-10, obj='saved best5 '+label+' trade fields')
    if ranked['rank'].tolist() != list(range(1, len(expected)+1)):
        raise ValueError('Saved best5 rank numbers mismatch')
    if ranked.removed.tolist() != [i < count for i in range(len(expected))]:
        raise ValueError('Saved best5 selection flags mismatch')
    last = days.groupby('ticker').den.max()
    chosen = expected.head(count)
    day = pd.to_datetime(chosen.vyhod).dt.normalize()
    day = day.where(day.notna(), chosen.ticker.map(last))
    if not pd.to_datetime(selected.deduction_day).reset_index(drop=True).equals(day.reset_index(drop=True)):
        raise ValueError('Saved best5 deduction dates mismatch')
    compare_days(tables['best5_reduced_days'], reduced, 'saved best5 reduced days')
    return reduced, count


def deviations(metrics, target):
    out = {}
    for key in ('sharpe_ew', 'dohodnost_pct', 'prosadka_pct', 'dolya_pribylnyh_dnej_pct'):
        value, goal = float(metrics[key]), float(target[key])
        if np.isnan(value):
            out[key] = float('nan')
        elif key == 'prosadka_pct':
            out[key] = max(0., (abs(value)-abs(goal))/abs(goal))
        else:
            out[key] = max(0., (goal-value)/abs(goal))
    return out


def verify_view(tables, metrics, strategy, target_values):
    if not metrics:
        return False
    if not set(SIX).issubset(metrics):
        raise ValueError('Partial saved monetary metrics')
    if not NEEDED.issubset(tables):
        raise ValueError('Saved monetary verification cannot reconstruct missing files')
    if strategy not in target_values:
        raise ValueError('Saved target values unavailable for monetary check')
    P, ST = helpers()
    days, saved_rate = tables['dni'], tables['rate']
    rate = pd.Series(saved_rate.rate.to_numpy(), index=pd.DatetimeIndex(saved_rate.date))
    tickers = sorted(tables.get('positions', days).ticker.unique())
    recomputed = P.pokazateli(days, rate, WINDOW, tickers)
    for key in SIX:
        close_number(recomputed[key], metrics[key], key)
    portfolio = P.ryad_portfelya(days, rate, WINDOW, tickers)
    for year in range(2015, 2022):
        value = P.srez_goda(portfolio, pd.Timestamp(year, 1, 1),
            min(pd.Timestamp(year, 12, 31), WINDOW[1]))['sharpe_ew']
        close_number(value, metrics['years'][str(year)], 'year '+str(year))
    for name, window in (('R1', (WINDOW[0], pd.Timestamp('2018-12-31'))),
                         ('R2', (pd.Timestamp('2019-01-01'), WINDOW[1]))):
        close_number(P.pokazateli(days, rate, window, tickers)['sharpe_ew'], metrics[name], name)
    reduced, count = verify_ranking(tables, ST)
    close_number(P.pokazateli(reduced, rate, WINDOW, tickers)['sharpe_ew'],
                 metrics['without_best5'], 'without_best5')
    close_number(count, metrics['removed_best5'], 'removed_best5')
    gap = deviations(recomputed, target_values[strategy])
    measure = float('nan') if any(np.isnan(x) for x in gap.values()) else max(gap.values())
    close_number(measure, metrics['mera'], 'measure from saved targets')
    for key, value in gap.items():
        close_number(value, metrics['deviations'][key], 'deviation '+key)
    return True
