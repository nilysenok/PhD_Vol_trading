"""C131 author-side pure in-memory callbacks. No history loader or CLI."""
import numpy as np
import pandas as pd

from c102_provenance import digest
from c104_book import assemble, score_result as inherited_score
from c106_book import input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c109_spec import GROUPS
from c110_saved_source import NATIVE
from c110_spec import SOURCE_FIELDS
from c112_book import control_result
from c114_pipeline import SourceCache as Native
from c114_votes import STEP
from c131_author_hours import source
from c131_author_orders import execute

ALL_IDS = ('C131:CTRL-S6', 'C131:REF118-S6', 'C131:BASE-S6', 'C131:LEFT-S6',
           'C131:RIGHT-S6', 'C131:OLD-S6', 'C131:DAY-S6', 'C131:T-S6')
R_YEARS = tuple(range(2015, 2022))
SYMBOLS = frozenset(t for group in GROUPS for t in group)
COMMON = ['den', 'A20', 'Q0', 'A20_defined', 'Q0_defined']


class SourceCache(Native):
    """Reusable native source and unfiltered, unexecuted anchor records only."""
    def __init__(self):
        super().__init__()
        self.hours = None
        self.night = None


def _validate(market, years):
    if (set(market['bary']) != SYMBOLS or len(market['bumagi']) != len(SYMBOLS)
            or set(market['bumagi']) != SYMBOLS):
        raise ValueError('C131 needs fixed17')
    days = pd.DatetimeIndex(market['dni'])
    grid = pd.DatetimeIndex(market['setka'])
    if (not len(grid) or grid.hasnans or grid.tz is not None or not grid.is_unique
            or not grid.is_monotonic_increasing or not days.equals(grid.normalize().unique())):
        raise ValueError('C131 invalid calendar')
    if grid[0] < pd.Timestamp('2014-01-01') or grid[-1] >= pd.Timestamp('2021-12-31'):
        raise ValueError('C131 time outside R and warmup')
    expected = sorted(set(int(y) for y in days.year if y>=2015))
    actual = expected if years is None else list(years)
    if actual != expected or any(type(y) is not int for y in actual):
        raise ValueError('C131 policy years')
    found = np.zeros(len(grid), bool)
    for frame in market['bary'].values():
        if not len(frame) or not frame.columns.is_unique or not set(SOURCE_FIELDS).issubset(frame):
            raise ValueError('Invalid C131 raw columns')
        time = pd.DatetimeIndex(frame.vremya)
        if time.tz is not None or time.hasnans or not time.is_monotonic_increasing or not time.is_unique:
            raise ValueError('Invalid C131 raw times')
        ix = grid.get_indexer(time)
        if ((ix < 0).any() or not np.array_equal(ix, frame.i_setki)
                or not pd.DatetimeIndex(frame.den).equals(time.normalize())
                or not np.array_equal(days.get_indexer(time.normalize()), frame.i_dnya)):
            raise ValueError('C131 raw grid mismatch')
        found[ix] = True
    if not found.all():
        raise ValueError('C131 grid not the union of raw bars')
    return actual


def _context_tables(contexts):
    native, common = [], []
    for ticker, ctx in sorted(contexts.items()):
        table = ctx['standard'][list(NATIVE)].copy()
        table.insert(0, 'ticker', ticker)
        native.append(table)
        table = ctx['days'].rename_axis('den').reset_index()[COMMON].copy()
        table.insert(0, 'ticker', ticker)
        common.append(table)
    return dict(source_native=pd.concat(native, ignore_index=True),
                source_common=pd.concat(common, ignore_index=True))


def _central(market, name, cache, years, offset, tables):
    if name not in ALL_IDS[1:] or type(offset) is not int or offset != 0:
        raise ValueError('Unknown C131 policy or offset')
    policy = name.split(':')[1].split('-')[0]
    if 'dni' not in market or not len(market['dni']):
        raise ValueError('Missing C131 calendar')
    original = market
    market = prepare_market_boundary(original)
    # The boundary can fill omitted indices on generated examples. Never
    # silently repair inconsistent supplied dates or indices in that case.
    if market is not original:
        for key in ('dni','setka'):
            if key in original and not pd.DatetimeIndex(original[key]).equals(market[key]):
                raise ValueError('C131 supplied calendar disagrees with raw times')
        for t, frame in original['bary'].items():
            for key in ('den', 'i_dnya', 'i_setki'):
                if key in frame and not np.array_equal(frame[key], market['bary'][t][key]):
                    raise ValueError('C131 supplied index disagrees with raw times')
    calendar = _validate(market, years)
    damage = cache.bind(market)
    # A failed bind is never a cache hit on the next invocation.
    if damage:
        cache.hours = cache.night = None
    start = market['setka'][0]
    horizon = market['setka'][-1]+STEP
    if damage:
        at, phase, ticker = damage
        horizon = at if phase else at-pd.Timedelta(nanoseconds=1)
    tables.update(source(cache, policy, start, horizon, damage))
    contexts = cache.contexts
    if damage:
        # Keep valid executions at opens whose close is not available yet.
        contexts = {t: dict(bars=b.loc[b.vremya < at].reset_index(drop=True))
                    for t, b in market['bary'].items()}
    positions = execute(contexts, policy, tables, horizon, partial=bool(damage))
    if damage:
        cache.hours = cache.night = None
        bar_start = at if phase else at-STEP
        bar = pd.DatetimeIndex(market['bary'][ticker].vremya).get_loc(bar_start)
        failure = ValueError('C131 OHLCV corruption '+str(damage))
        failure.c131_damage = (at, int(phase), ticker, int(bar))
        failure.c131_partial_ticker = ticker
        raise failure
    tables.update(assemble(market, positions))
    tables.update(_context_tables(contexts))
    tables['source_calendar'] = pd.DataFrame(dict(date=market['dni']))
    raw = {t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables, market=market,
                metadata=dict(policy_id=name, offset=offset, policy_years=calendar,
                              input_arrays=input_proof(market),
                              input_bar_inventory=input_inventory(market),
                              source_digest=digest(raw), feature_version='C131:T-S6:1'))
    rate_evidence(view)
    return dict(views={'primary':view})


def central_result(market, name, *, cache=None, years=None, offset=0):
    tables = {}
    try:
        return _central(market, name, SourceCache() if cache is None else cache, years, offset, tables)
    except BaseException as exc:
        exc.c131_partial = tables
        if cache is not None and cache.input_key is None:
            cache.hours = cache.night = None
        raise


def score_result(result, strategy):
    if strategy != 'S6':
        raise ValueError('C131 only S6')
    return inherited_score(result, strategy)


def callbacks(full, standard, original, descriptors):
    if set(descriptors) != {'S5', 'S6'}:
        raise ValueError('Missing C131 control descriptor')
    cache = SourceCache()
    output = {ALL_IDS[0]:lambda: control_result(full, standard, original, descriptors['S6'])}
    for name in ALL_IDS[1:]:
        output[name] = lambda name=name: central_result(full, name, cache=cache, years=R_YEARS)
    return output
