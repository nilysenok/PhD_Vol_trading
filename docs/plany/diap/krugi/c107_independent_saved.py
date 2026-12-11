"""C107 semantic saved-artifact validation; no loaders, fitting or repair."""
import math
import numpy as np
import pandas as pd
from c107_independent_teacher import window_excess
from c107_independent_saved_models import verify_models, verify_prediction_inventory


def _calendar(tables, source_end):
    positions, calendar = tables['positions'], tables['source_calendar']
    if positions['ticker'].nunique() != 17:
        raise ValueError('fixed17 source positions required')
    times = pd.to_datetime(positions['vremya'])
    for _, frame in positions.groupby('ticker'):
        order = frame.sort_values('bar')
        stamps = pd.DatetimeIndex(order['vremya'])
        if order['bar'].tolist() != list(range(len(order))) or (np.diff(stamps.values) < np.timedelta64(10, 'm')).any():
            raise ValueError('saved own bar order/grid corrupt')
    if ((source_end is not None and (times >= pd.Timestamp(source_end)+pd.Timedelta(days=1)).any())
            or (times < pd.Timestamp('2014-01-01')).any()):
        raise ValueError('saved raw source outside bounded development frame')
    if not positions['position'].isin([0, 1]).all():
        raise ValueError('binary long-only positions violated')
    if (positions.loc[times < pd.Timestamp('2015-01-01'), 'position'] != 0).any():
        raise ValueError('real2014 position inheritance')
    dates = pd.DatetimeIndex(sorted(times.dt.normalize().unique()))
    saved = pd.DatetimeIndex(pd.to_datetime(calendar['date']))
    if not saved.equals(dates):
        raise ValueError('saved global financial calendar differs from raw union')
    gaps = np.ones(len(dates))
    gaps[1:] = np.diff(dates.values).astype('timedelta64[D]').astype(float)
    if not np.array_equal(calendar['cal'].to_numpy(), gaps):
        raise ValueError('global calendar gaps corrupt/reset')
    rates = pd.Series(calendar['annual_rate'].to_numpy(float), index=dates)
    if not np.isfinite(rates).all():
        raise ValueError('nonfinite saved rates')
    financial_rate = tables['rate'].set_index('date')['rate'].reindex(dates).to_numpy(float)
    if not np.array_equal(financial_rate, rates.to_numpy()):
        raise ValueError('teacher global rates differ from actual financial view')
    return dates, rates


def _papers(tables, calendar, rates):
    papers, days = tables['paper_campaigns'], tables['paper_days']
    if papers['sample_id'].duplicated().any():
        raise ValueError('overlapping campaigns must have distinct IDs')
    raw = {t: frame.sort_values('bar').reset_index(drop=True)
           for t, frame in tables['positions'].groupby('ticker')}
    for _, row in papers.iterrows():
        selected = days.loc[days['sample_id'] == row['sample_id']]
        if row['status'] != 'closed':
            if row['status'] not in ('unfinished', 'unexecuted'):
                raise ValueError('unknown paper status')
            if pd.notna(row['label_end']) or pd.notna(row['ticks']) or len(selected):
                raise ValueError('unobserved exit carries closed teacher evidence')
            continue
        frame = raw[row['ticker']]
        e, f = int(row['entry_bar']), int(row['exit_bar'])
        from c107_independent_papers import paper_exit
        signal = pd.Timestamp(row['signal_time'])
        signal_index = pd.DatetimeIndex(frame['vremya']).searchsorted(signal-pd.Timedelta(minutes=10))
        if (signal.hour != 12 or signal.minute != 0 or signal.weekday() > 4
                or e != signal_index+1 or pd.Timestamp(frame.iloc[e]['vremya']).normalize() != signal.normalize()
                or pd.Timestamp(frame.iloc[e]['vremya']) >= signal.normalize()+pd.Timedelta(hours=18)):
            raise ValueError('paper next-open/date clock corrupt')
        if paper_exit(frame, e, float(row['lower']), float(row['target']), int(row['deadline_days'])) != f:
            raise ValueError('paper passive exit differs from frozen barriers/cap')
        expected = window_excess(frame, calendar, rates, e, f)
        if pd.Timestamp(row['label_end']) != expected['label_end']:
            raise ValueError('paper label availability corrupt')
        if int(row['ticks']) != expected['ticks'] or abs(float(row['y_exc'])-expected['y_exc']) > 1e-12:
            raise ValueError('paper unit-excess teacher corrupt')
        observed = selected.set_index('den').sort_index()
        full = expected['days'].set_index('den')
        # Compact rows may omit missing-own days only; their n/e are defined0.
        if not observed.index.isin(full.index).all():
            raise ValueError('paper day outside campaign financial interval')
        missing = full.loc[~full.index.isin(observed.index)]
        if len(missing) and (missing[['net', 'eksp']].to_numpy() != 0).any():
            raise ValueError('paper missing observed-own financial day')
        for column in ('net', 'eksp', 'calendar_gap', 'annual_rate', 'rf_unit', 'rf_cost', 'excess'):
            if not np.allclose(observed[column], full.loc[observed.index, column], rtol=0, atol=1e-12):
                raise ValueError('paper day decomposition corrupt')
    return papers


def _selection(tables, papers, name):
    for _, year in tables['model_years'].iterrows():
        cutoff = pd.Timestamp(int(year['year']), 1, 1)
        eligible = papers.loc[(papers['status'] == 'closed') & papers['defined'].astype(bool) &
                              (pd.to_datetime(papers['signal_time']) >= pd.Timestamp('2014-01-01')) &
                              (pd.to_datetime(papers['label_end']) < cutoff)]
        eligible = eligible.sort_values(['signal_time', 'ticker', 'centre_id'], kind='stable')
        actual = tables['model_training'].loc[tables['model_training']['year'] == int(year['year'])]
        actual = actual.sort_values('selected_order')
        if actual['sample_id'].tolist() != eligible['sample_id'].tolist():
            raise ValueError('annual ALL closed selected pool differs')
        if len(actual):
            expected_y = eligible.set_index('sample_id').loc[actual['sample_id'], 'y_exc'].to_numpy(float)
            if not np.allclose(actual['y_exc'], expected_y, rtol=0, atol=0, equal_nan=True):
                raise ValueError('selected training targets differ from paper outcomes')


def verify_candidate(tables, name, *, policy_years=None, source_end=None):
    if policy_years is None:
        raise ValueError('generic saved helper requires explicitly declared policy years')
    policy_years = sorted(set(int(y) for y in policy_years))
    calendar, rates = _calendar(tables, source_end)
    papers = _papers(tables, calendar, rates)
    opportunities = tables['opportunities']
    if (opportunities['sample_id'].duplicated().any() or
            opportunities.duplicated(['ticker', 'signal_time']).any() or
            set(opportunities['sample_id']) != set(papers['sample_id'])):
        raise ValueError('full clock/paper inventory omitted or duplicated')
    _paper_fills(tables, papers)
    _selection(tables, papers, name)
    verify_models(tables, name, policy_years)
    verify_prediction_inventory(tables, name)
    _execution(tables, name)
    return dict(status='PASS', name=name, historical_reruns=0)


def _paper_fills(tables, papers):
    ledger = tables['paper_ledger']
    if not ledger['sample_id'].isin(papers['sample_id']).all():
        raise ValueError('paper fill references unknown ID')
    for _, row in papers.iterrows():
        fills = ledger.loc[ledger['sample_id'] == row['sample_id']].sort_values('bar')
        count = {'unexecuted': 0, 'unfinished': 1, 'closed': 2}[row['status']]
        if len(fills) != count or (len(fills) and not (fills['fee'] == .0005).all()):
            raise ValueError('paper isolated execution fee/count corrupt')
        if count and (fills['bar'].iloc[0] != row['entry_bar'] or fills['x'].iloc[0] != 1):
            raise ValueError('paper entry fill corrupt')
        if count == 2 and (fills['bar'].iloc[-1] != row['exit_bar'] or fills['x'].iloc[-1] != 0):
            raise ValueError('paper exit fill corrupt')


def _execution(tables, name):
    import json
    from c107_independent_execution import execute
    years = tables['model_years'].set_index('year')
    fits = {int(row['year']): dict(valid=bool(years.loc[row['year'], 'valid']),
                                  model=json.loads(row['model_json']))
            for _, row in tables['model_trees'].iterrows()}
    opportunities = tables['opportunities']
    if len(opportunities) and not (pd.to_datetime(opportunities['day']).dt.year == opportunities['model_year']).all():
        raise ValueError('entry model is not frozen current-year snapshot')
    frames = {ticker: part.sort_values('bar').reset_index(drop=True)
              for ticker, part in tables['positions'].groupby('ticker')}
    expected = execute(frames, opportunities, fits, name)
    for ticker, raw in frames.items():
        if not np.array_equal(expected[ticker]['position'], raw['position'].to_numpy()):
            raise ValueError('actual position/execution differs from saved models/opportunities')
