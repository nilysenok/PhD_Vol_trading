"""C128 loss and group decisions on independent actual books."""
import pandas as pd
from c102_provenance import digest
from c104_book import assemble, score_result
from c106_book import input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c110_spec import SOURCE_FIELDS
from c112_book import context_tables, control_result
from c114_pipeline import SourceCache
from c118_sides import evaluate as reference
from c116_orders import execution
from c128_observe import previous, observe
from c128_orders import execute
from c128_spec import PAIRS
from c128_spec import CENTRES, DIAGNOSTICS, CONTROL_IDS, R_YEARS, strategy_for, ALL_IDS


def _central(market,name,cache,years,offset,tables):
    if type(offset)!=int or offset not in (-1,0,1):
        raise ValueError('Unknown C128 offset')
    if name not in CENTRES and (name not in DIAGNOSTICS or offset):
        raise ValueError('Unknown C128 centre')
    prior = getattr(cache,'prior',None)
    if name in PAIRS and prior is None:
        raise ValueError('Reference S5 required before pair conflict')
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
    if name in PAIRS and cache.ref_years!=calendar:
        raise ValueError('REF policy years mismatch')
    damage = cache.bind(market)
    strategy = strategy_for(name)
    original = name.startswith('C128:REF118-')
    tables.update(reference(cache.contexts,'C118:'+strategy+'-1',offset if strategy=='S5' else 0,damage))
    horizon = damage[0] if damage else max(b.vremya.max() for b in market['bary'].values())+pd.Timedelta(minutes=10)
    audit = []
    if not original and strategy=='S6':
        audit,day = observe(cache.contexts,name,offset,horizon,damage)
        if len(day):
            evening = tables['events']
            combined = pd.concat([day,evening] if len(evening) else [day],ignore_index=True)
            tables['events'] = combined.sort_values(['ticker','bar']).reset_index(drop=True)
    if damage:
        # Keep fills on opens already observable before a later close error.
        for ticker,ctx in cache.contexts.items():
            raw_bars = market['bary'][ticker]
            ctx['bars'] = raw_bars.loc[raw_bars.vremya<damage[0]].reset_index(drop=True)
    if original:
        positions = execution(cache.contexts,strategy,tables,horizon)
    else:
        positions = execute(cache.contexts,tables,name,horizon,audit,prior)
    for k in ('events','decisions','orders','ledger'):
        tables[k] = tables[k].sort_values(['ticker','bar'],kind='stable').reset_index(drop=True)
    if damage:
        raise ValueError('C128 OHLCV corruption '+str(damage))
    tables.update(assemble(market,positions))
    generated = {t:dict(aux=dict(native_state=c['standard'])) for t,c in cache.contexts.items()}
    tables.update(context_tables(cache,generated))
    tables['source_calendar'] = pd.DataFrame(dict(date=dates))
    raw = {t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables, market=market, metadata=dict(policy_id=name,offset=offset,
        policy_years=list(map(int,calendar)), input_arrays=input_proof(market),
        input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
    rate_evidence(view)
    if name=='C128:REF118-S5':
        tables['prior'] = previous(tables)
        cache.prior = tables['prior'].copy(deep=True)
        cache.ref_years = list(calendar)
    return dict(views={'primary':view})


def central_result(market,name,*,cache=None,years=None,offset=0):
    tables = {}
    try:
        return _central(market,name,SourceCache() if cache is None else cache,years,offset,tables)
    except BaseException as error:
        error.c128_partial = tables
        raise


def callbacks(full,standard,original,descriptors):
    cache = SourceCache()
    result = {n:lambda name=n:central_result(full,name,cache=cache,years=R_YEARS) for n in ALL_IDS if n not in CONTROL_IDS}
    for control in CONTROL_IDS:
        result[control] = lambda s=control[-2:]:control_result(full,standard,original,descriptors[s])
    return {n:result[n] for n in ALL_IDS}
