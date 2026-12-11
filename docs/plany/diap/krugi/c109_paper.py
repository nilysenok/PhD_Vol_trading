"""Frozen RECOVERY/ACCEPT paper policies; no model/actual-position feedback."""
import numpy as np
import pandas as pd
from c107_context import prepare_market
from c107_paper import paper_samples as canonical_papers
from c109_spec import parameter_for
from c109_teacher import utility_days


def paper_samples(market, name, parameter=None, *, context=None):
    parameter_for(name, parameter)
    context = prepare_market(market['bary'], market.get('dni')) if context is None else context
    alias = name[:3]+('2' if name.endswith('-3') else '1')
    policy_parameter = .65 if name.endswith('-3') else 3
    cache = context.setdefault('c109_paper_cache', {})
    if alias not in cache:
        cache[alias] = canonical_papers(market, alias, policy_parameter, context=context)
    base = cache[alias]
    samples, days, ledger = (base[key].copy() for key in ('samples', 'paper_days', 'paper_ledger'))
    identifier = lambda value: 'C109|'+name+str(value)[len(alias):]
    for frame in (samples, days, ledger):
        if 'sample_id' in frame:
            frame['sample_id'] = frame.sample_id.map(identifier)
    samples['centre_id'] = name
    samples['namespace'] = 'c109_counterfactual_unit_excess_and_day_utility'
    samples['U'] = pd.Series(pd.NA, index=samples.index, dtype='Int64')
    samples['U_ticks'] = pd.Series(None, index=samples.index, dtype=object)
    if len(days):
        days = utility_days(days)
        utilities = days.groupby('sample_id', sort=False).u.sum().to_dict()
        closed = samples.status == 'closed'
        if any(identifier not in utilities for identifier in samples.loc[closed, 'sample_id']):
            raise ValueError('Closed paper lacks its original-date nominal day evidence')
        samples.loc[closed, 'U'] = samples.loc[closed, 'sample_id'].map(utilities).astype('int64')
        samples.loc[closed, 'U_ticks'] = [str(1000000*int(x)) for x in samples.loc[closed, 'U']]
    elif (samples.status == 'closed').any():
        raise ValueError('Closed papers require a persisted financial day book')
    if days.empty:
        days = pd.DataFrame(columns=['sample_id', 'den', 'net', 'eksp', 'vhody', 'oborot',
            'komissiya', 'price_gap', 'price_body', 'dividend', 'fee', 'calendar_gap',
            'annual_rate', 'rf_unit', 'rf_cost', 'excess', 'own_day', 'active', 'win', 'u'])
    if ledger.empty:
        ledger = pd.DataFrame(columns=['sample_id', 'bar', 'timestamp', 'old_x', 'x',
                                       'delta_x', 'fee', 'reason'])
    return dict(samples=samples, paper_days=days, paper_ledger=ledger, context=context)
