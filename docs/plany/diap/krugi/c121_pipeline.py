"""C121 fractional campaign execution on independent actual books."""
import pandas as pd
from c102_provenance import digest
from c104_book import assemble, score_result
from c106_book import input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c110_spec import SOURCE_FIELDS
from c112_book import context_tables, control_result
from c114_pipeline import SourceCache
from c110_source import generate
from c121_execution import execute
from c121_spec import CENTRES, CONTROL_IDS, DIAGNOSTICS, R_YEARS, strategy_for


def _central(market,name,cache,years,offset,tables):
    if type(offset)!=int or offset not in (-1,0,1):
        raise ValueError('Unknown C121 offset')
    if name not in CENTRES and (name not in DIAGNOSTICS or offset!=0):
        raise ValueError('Unknown C121 centre')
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
    strategy = strategy_for(name)
    generated = {t:generate(ctx,strategy) for t,ctx in cache.contexts.items()}
    parts = [g['events'] for g in generated.values()]
    tables['events'] = pd.concat([x for x in parts if len(x)] or parts[:1],ignore_index=True)
    positions = execute(market['bary'],name,offset,tables,damage)
    if damage:
        raise ValueError('C121 OHLCV corruption '+str(damage))
    tables.update(context_tables(cache,generated))
    tables['source_calendar'] = pd.DataFrame(dict(date=dates))
    views = {}
    for kind in (('primary','half') if ':B0-' in name else ('primary',)):
        logs = tables.copy()
        path = positions
        if kind=='half':
            path = {t:.5*x for t,x in positions.items()}
            changes = logs['ledger'].copy()
            for field in ('old_x','x','fee'):
                changes[field] = changes[field]*.5
            logs['ledger'] = changes
        logs.update(assemble(market,path))
        views[kind] = publish(market,logs,name,offset,calendar)
    return dict(views=views)


def publish(market,tables,name,offset,calendar):
    raw = {t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables, market=market, metadata=dict(policy_id=name,offset=offset,
        policy_years=list(map(int,calendar)), input_arrays=input_proof(market),
        input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
    rate_evidence(view)
    return view


def central_result(market,name,*,cache=None,years=None,offset=0):
    tables = {}
    try:
        return _central(market,name,SourceCache() if cache is None else cache,years,offset,tables)
    except BaseException as error:
        error.c121_partial = tables
        raise


def callbacks(full,standard,original,descriptors):
    cache = SourceCache()
    result = {n:lambda name=n:central_result(full,name,cache=cache,years=R_YEARS) for n in CENTRES+DIAGNOSTICS}
    for control in CONTROL_IDS:
        result[control] = lambda s=control[-2:]:control_result(full,standard,original,descriptors[s])
    return result
