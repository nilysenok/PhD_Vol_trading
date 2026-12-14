"""C114 simultaneous triple vote and frozen B0 execution on independent actual books."""
import pandas as pd
from c102_provenance import digest
from c104_book import assemble, score_result
from c106_book import input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c109_inputs import input_proof
from c110_execution import simulate
from c110_spec import SOURCE_FIELDS
from c112_book import SourceCache as Native, control_result, context_tables, tagged
import numpy as np
from c109_spec import GROUPS
from c110_source import prepare
from c114_votes import vote, first_damage, STEP

CENTRES = tuple(f'C114:S{s}-{m}' for s in (5,6) for m in (1,2,3))
CONTROL_IDS = ('C114:CTRL-S5','C114:CTRL-S6')
R_YEARS = tuple(range(2015,2022))


class SourceCache(Native):
    def bind(self, market):
        frames = market['bary']
        if sorted(frames)!=sorted(t for group in GROUPS for t in group):
            raise ValueError('Expected C109 fixed17')
        key = digest({k:v for k,v in market.items() if k!='klyuch'})
        if self.input_key is not None and key!=self.input_key:
            raise ValueError('C114 cache inputs changed')
        if self.input_key is not None:
            return None
        damage = first_damage(frames)
        ready = {}
        for ticker, raw in sorted(frames.items()):
            if damage:
                at,opening,_ = damage
                end = pd.DatetimeIndex(raw.vremya)+STEP
                raw = raw.loc[end<=at if opening else end<at]
            ctx = prepare(raw,ticker)
            for k in ('A20','Q0'):
                values = ctx['days'][k]
                if np.isinf(values).any() or not np.isfinite(values[ctx['days'][k+'_defined']]).all():
                    raise ValueError('Corrupt defined '+k)
            ready[ticker] = ctx
        self.contexts = ready
        if not damage:
            self.input_key = key
        return damage


def execution(cache,name,tables):
    positions, parts = {}, {'decisions':[], 'ledger':[]}
    events = tables['events']
    try:
        for ticker,ctx in cache.contexts.items():
            selected = events.loc[events.ticker==ticker].reset_index(drop=True)
            result = simulate(ctx,dict(events=selected),'B0-'+name[5:7])
            positions[ticker] = result['position']
            for k in parts:
                parts[k].append(tagged(result[k],ticker))
    finally:
        for k,frames in parts.items():
            if frames:
                tables[k] = pd.concat([f for f in frames if len(f)] or frames[:1],ignore_index=True)
    if 'decisions' in tables:
        rows = tables['decisions']
        cancelled = rows.loc[rows.action=='unexecuted'].rename(columns={'decision_time':'timestamp'})
        tables['cancellations'] = cancelled[['ticker','source_id','bar','timestamp','reason']].reset_index(drop=True)
        tables['decisions'] = rows.loc[rows.action=='source'].reset_index(drop=True)[['ticker','source_id','bar','decision_time',
                                                  'action','selected','reason']]
    return positions


def _central(market,name,cache,years,h,tables):
    if type(h)!=int or h not in (20,30,40):
        raise ValueError('Unknown C114 horizon')
    if name not in CENTRES:
        raise ValueError('Unknown C114 centre')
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
    tables.update(vote(cache.contexts,name,h))
    if damage:
        # Keep fills on opens already observable before a later close error.
        for ticker,ctx in cache.contexts.items():
            raw_bars = market['bary'][ticker]
            ctx['bars'] = raw_bars.loc[raw_bars.vremya<damage[0]].reset_index(drop=True)
    positions = execution(cache,name,tables)
    if damage:
        raise ValueError('C114 OHLCV corruption '+str(damage))
    tables.update(assemble(market,positions))
    generated = {t:dict(aux=dict(native_state=c['standard'])) for t,c in cache.contexts.items()}
    tables.update(context_tables(cache,generated))
    tables['source_calendar'] = pd.DataFrame(dict(date=dates))
    raw = {t:b[list(SOURCE_FIELDS)] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables, market=market, metadata=dict(policy_id=name,h=h,
        policy_years=list(map(int,calendar)), input_arrays=input_proof(market),
        input_bar_inventory=input_inventory(market),source_digest=digest(raw)))
    rate_evidence(view)
    return dict(views={'primary':view})


def central_result(market,name,*,cache=None,years=None,h=30):
    tables = {}
    try:
        return _central(market,name,SourceCache() if cache is None else cache,years,h,tables)
    except BaseException as error:
        error.c114_partial = tables
        raise


def callbacks(full,standard,original,descriptors):
    cache = SourceCache()
    result = {n:lambda name=n:central_result(full,name,cache=cache,years=R_YEARS) for n in CENTRES}
    for control in CONTROL_IDS:
        result[control] = lambda s=control[-2:]:control_result(full,standard,original,descriptors[s])
    return result
