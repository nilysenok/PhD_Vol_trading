"""C117 exact volume comparisons at 17:50 and frozen B0 execution on independent actual books."""
import pandas as pd
import numpy as np
from c102_provenance import digest
from c104_book import assemble, score_result
from c106_book import input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c110_execution import simulate
from c110_spec import SOURCE_FIELDS
from c112_book import context_tables, control_result
from c114_pipeline import SourceCache, execution
from c117_evening import screen, QUOTAS

CENTRES = tuple(f'C117:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS = ('C117:CTRL-S5','C117:CTRL-S6')
R_YEARS = tuple(range(2015,2022))


def _central(market,name,cache,years,q,tables):
    if type(q)!=tuple or any(type(i)!=int for i in q) or q not in QUOTAS:
        raise ValueError('Unknown C117 signed order threshold')
    if name not in CENTRES:
        raise ValueError('Unknown C117 centre')
    if 'dni' not in market or len(market['dni'])==0:
        raise ValueError('Missing financial calendar')
    dates = pd.DatetimeIndex(market['dni'])
    expected = pd.DatetimeIndex(sorted(set().union(
        *(set(pd.DatetimeIndex(b.vremya).normalize()) for b in market['bary'].values()))))
    if dates.tz is not None or dates.hasnans or not expected.equals(dates):
        raise ValueError('Financial calendar disagrees with raw dates')
    market = prepare_market_boundary(market)
    actual_years = {int(y) for y in dates.year if y>=2015}
    calendar = sorted(actual_years) if years is None else list(years)
    if (any(type(y) is not int for y in calendar) or len(calendar)!=len(actual_years)
            or set(calendar)!=actual_years):
        raise ValueError('Missing or extra policy years')
    damage = cache.bind(market)
    tables.update(screen(cache.contexts,name,q,damage))
    if damage:
        # Keep fills on opens already observable before a later close error.
        for ticker,ctx in cache.contexts.items():
            raw_bars = market['bary'][ticker]
            ctx['bars'] = raw_bars.loc[raw_bars.vremya<damage[0]].reset_index(drop=True)
    positions = execution(cache,name,tables)
    rows = tables['decisions']
    if not all(type(v) in (bool,np.bool_) for v in rows.selected):
        raise ValueError('Non-boolean C117 decision')
    rows['selected'] = rows.selected.astype(bool)
    if damage:
        raise ValueError('C117 OHLCV corruption '+str(damage))
    tables.update(assemble(market,positions))
    generated = {t:dict(aux=dict(native_state=c['standard'])) for t,c in cache.contexts.items()}
    tables.update(context_tables(cache,generated))
    tables['source_calendar'] = pd.DataFrame(dict(date=dates))
    raw = {t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables, market=market, metadata=dict(policy_id=name,q=list(q),
        policy_years=list(map(int,calendar)), input_arrays=input_proof(market),
        input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
    rate_evidence(view)
    return dict(views={'primary':view})


def central_result(market,name,*,cache=None,years=None,q=(0,1)):
    tables = {}
    try:
        return _central(market,name,SourceCache() if cache is None else cache,years,q,tables)
    except BaseException as error:
        error.c117_partial = tables
        raise


def callbacks(full,standard,original,descriptors):
    cache = SourceCache()
    result = {n:lambda name=n:central_result(full,name,cache=cache,years=R_YEARS) for n in CENTRES}
    for control in CONTROL_IDS:
        result[control] = lambda s=control[-2:]:control_result(full,standard,original,descriptors[s])
    return result
