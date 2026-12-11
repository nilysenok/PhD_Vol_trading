"""Pure observed-input definition audit on saved arrays, cached once per SHA."""
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c107_context import prepare_market, clock_table


def reference_clock(tables, view, cache):
    proof = view['metadata']['input_arrays']
    key = canonical(proof)
    if key not in cache:
        frames = {}
        for ticker, raw in tables['positions'].groupby('ticker', sort=False):
            frames[ticker] = raw.sort_values('bar')[proof['frames'][ticker]['columns']].reset_index(drop=True)
        context = prepare_market(frames, pd.DatetimeIndex(tables['source_calendar'].date))
        cache[key] = clock_table(context, relative=False)
    return cache[key]


def verify_features(tables, view, cache):
    reference = reference_clock(tables, view, cache).sort_values(['ticker', 'signal_time']).reset_index(drop=True)
    opportunity = tables['opportunities'].sort_values(['ticker', 'signal_time']).reset_index(drop=True)
    paper = tables['paper_campaigns'].sort_values(['ticker', 'signal_time']).reset_index(drop=True)
    if len(reference) != len(opportunity) or len(paper) != len(reference):
        raise ValueError('Saved source arrays imply a different fixed-clock inventory')
    for column in ('ticker', 'day', 'signal_time', 'signal_bar', 'ready'):
        for actual in (opportunity, paper):
            pd.testing.assert_series_equal(actual[column], reference[column],
                                           check_dtype=False, check_names=False)
    float_columns = ['P', 'A', 'Q0', 'C', 'W', *[f'x{i}' for i in range(8)]]
    for actual in (opportunity, paper):
        if not np.allclose(actual[float_columns].to_numpy(dtype=float),
            reference[float_columns].to_numpy(dtype=float), rtol=0, atol=1e-12, equal_nan=True):
            raise ValueError('Observed feature/Pivot/VWAP definition differs from saved raw arrays')
        if not np.array_equal(actual[[f'b{i}' for i in range(8)]].to_numpy(),
                              reference[[f'b{i}' for i in range(8)]].to_numpy()):
            raise ValueError('Observed fixed bins differ from causal source definition')
    common = ['sample_id', 'eligible', 'anchor', 'lower', 'target', 'deadline_days', 'parameter']
    for column in common:
        if column in paper:
            pd.testing.assert_series_equal(opportunity[column], paper[column], check_dtype=False, check_names=False)
