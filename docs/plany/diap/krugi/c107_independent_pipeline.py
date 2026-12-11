"""Independent C107 pure bounded-array candidate callback; no implicit loaders."""
import math
import hashlib
import json
import numpy as np
import pandas as pd
from c107_independent_context import prepare, clock_rows
from c107_independent_papers import build_papers
from c107_independent_model_tables import fit_tables
from c107_independent_fit import bin_features, predict_integer
from c107_independent_execution import execute
from c107_independent_book import assemble

PREDICTION_COLUMNS = ['year', 'fit_id', 'score_ticks', 'role', 'clock', 'ticker']+['b'+str(i) for i in range(8)]
R_YEARS = tuple(range(2015, 2022))


def canonical_integer_columns(tables):
    columns = ('bar', 'entry_bar', 'exit_bar', 'model_year', 'deadline_days', 'signal_bar',
               'year', 'selected_order', 'rank', 'campaign', 'window_start', 'window_end',
               *('b'+str(i) for i in range(8)))
    for frame in tables.values():
        for column in set(columns).intersection(frame.columns):
            values = frame[column]
            for value in values.loc[values.notna()]:
                if not math.isfinite(float(value)) or int(value) != value:
                    raise ValueError('publication must not truncate fractional integer fields')
            frame[column] = values.astype('Int64' if values.isna().any() else 'int64')


def prediction_cohorts(current, ranks):
    parts = [current]
    if len(ranks):
        parts.append(ranks[PREDICTION_COLUMNS])
    result = pd.concat(parts, ignore_index=True)
    keys = ['clock', 'ticker', 'year', 'role']
    for _, group in result.groupby(keys, sort=False):
        if len(group) > 1 and len(group.drop_duplicates()) != 1:
            raise ValueError('same frozen snapshot cohort produced inconsistent forecasts')
    return result.drop_duplicates(keys).reset_index(drop=True)


def _opportunities(clocks, fits, name):
    opportunities, predictions = [], []
    for clock in clocks:
        day = pd.Timestamp(clock['day'])
        features = clock['features'] if clock['features'] is not None else [math.nan]*8
        bins = bin_features([features])[0] if clock['ready'] else [-1]*8
        fit = fits.get(day.year)
        score = predict_integer(fit['model'], [bins])[0] if fit and fit['valid'] and clock['ready'] else None
        row = {k: clock[k] for k in ('sample_id', 'ticker', 'day', 'signal_bar', 'signal_time', 'ready',
                                     'eligible', 'reason', 'lower', 'target', 'deadline_days', 'joint_ready')}
        row.update(model_year=day.year, score_ticks=None if score is None else str(score),
                   **{'x'+str(i): x for i, x in enumerate(features)},
                   **{'b'+str(i): b for i, b in enumerate(bins)})
        row.update(primitive_ready=clock['primitive_ready'], peer_ids=json.dumps(clock['peer_ids']))
        opportunities.append(row)
        if score is not None:
            predictions.append(dict(year=day.year, fit_id=f'{name}:{day.year}', score_ticks=str(score),
                role='current_entry', clock=clock['signal_time'], ticker=clock['ticker'],
                **{'b'+str(i): b for i, b in enumerate(bins)}))
    return pd.DataFrame(opportunities), pd.DataFrame(predictions, columns=PREDICTION_COLUMNS)


def _tagged(executed, key):
    frames = []
    for ticker, result in executed.items():
        frame = result[key].copy()
        if 'ticker' not in frame:
            frame.insert(0, 'ticker', ticker)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def central_result(market, name, *, parameter=None, ablation=False, years=None):
    if name not in ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3'):
        raise ValueError('unknown prospective centre')
    context = prepare(market['bary'])
    calendar, rates = context['dates'], market['stavka']
    policy_years = sorted(set(int(y) for y in (calendar.year if years is None else years) if int(y) >= 2015))
    if not policy_years:
        raise ValueError('at least one declared policy year>=2015 required')
    clocks = clock_rows(context, name)
    clocks, papers, days, paper_ledger = build_papers(market['bary'], clocks, name, calendar, rates,
                                      parameter=parameter, ablation=ablation)
    fits, model_tables = fit_tables(papers, name, policy_years)
    opportunities, predictions = _opportunities(clocks, fits, name)
    executed = execute(market['bary'], opportunities, fits, name,
                       context=dict(parameter=parameter, ablation=ablation))
    positions = {t: result['position'] for t, result in executed.items()}
    tables = assemble(market, positions)
    tables.update(model_tables, opportunities=opportunities, paper_campaigns=papers,
                  paper_days=days, paper_ledger=paper_ledger)
    gaps = np.ones(len(calendar))
    gaps[1:] = np.diff(calendar.values).astype('timedelta64[D]').astype(float)
    tables['source_calendar'] = pd.DataFrame(dict(date=calendar, cal=gaps,
                                                 annual_rate=rates.reindex(calendar).to_numpy(float)))
    for key in ('campaigns', 'decisions', 'states', 'ranks', 'ledger'):
        tables[key] = _tagged(executed, key)
    tables['events'] = opportunities.copy()
    active = tables['ranks']
    tables['model_predictions'] = prediction_cohorts(predictions, active)
    canonical_integer_columns(tables)
    inventory = {t: dict(rows=len(raw), time_sha256=hashlib.sha256(
        pd.DatetimeIndex(raw['vremya']).asi8.astype('<i8').tobytes()).hexdigest())
        for t, raw in market['bary'].items()}
    return dict(views={'primary': dict(tables=tables, market=market,
        metadata=dict(contract='C107', implementation='independent', name=name, policy_years=policy_years,
                      parameter=parameter, ablation=ablation, input_bar_inventory=inventory,
                      inherited_standard_days='c103_inputs.standard_days',
                      teacher='UNIT_EXCESS', predictor='independent rational integer boosting'))})
