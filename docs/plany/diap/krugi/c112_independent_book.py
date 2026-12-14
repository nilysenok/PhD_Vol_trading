"""Own C112 source/action/linear book, role-frozen independent107 money reducers."""
from pathlib import Path
import numpy as np
import pandas as pd
from c102_provenance import digest
from c104_provenance import source_closure, sha
from c107_book import prepare_market_boundary
from c107_independent_book import assemble, score_result
from c106_book import rate_evidence, input_inventory
from c109_inputs import input_proof
from c109_independent_controls import control_result
from c112_independent_source import prepare, generate
from c112_independent_actor import simulate
from c112_independent_schema import frame
from c112_independent_spec import definition

SOURCE_FIELDS = ('vremya', 'open', 'high', 'low', 'close', 'volume', 'div', 'zapret_div')


def tagged(table, ticker):
    value = table.copy(deep=True)
    if 'ticker' not in value:value.insert(0, 'ticker', ticker)
    if len(value) and not value.ticker.eq(ticker).all():raise ValueError('Wrong evidence ticker')
    return value


class SourceCache:
    def __init__(self):
        self.contexts, self.events, self.owner = {}, {}, {}
        self.input_key = None

    def source(self, market, strategy, callback):
        key = digest(dict(selected={k:v for k,v in market.items() if k != 'klyuch'},
            code={str(p):sha(p) for p in source_closure([Path(__file__)])}))
        if self.input_key is not None and key != self.input_key:raise ValueError('Changed own immutable source context')
        self.input_key = key
        if not self.contexts:self.contexts = {t:prepare(b,t) for t,b in sorted(market['bary'].items())}
        if strategy not in self.events:
            self.events[strategy] = {t:generate(ctx,strategy) for t,ctx in self.contexts.items()}
            self.owner[strategy] = callback
        return self.events[strategy]


def context_tables(cache):
    native, common = [], []
    for ticker,ctx in cache.contexts.items():
        table = ctx['standard'].copy().rename(columns={'Cprev_day':'previous_day_close'})
        table['zone'] = table.close >= table.Wstd+.6*table.A14
        table['previous_zone'] = table.zone.shift(fill_value=True)
        table['cross_S5'] = (table.close.shift()<=table.R3)&(table.close>table.R3)
        table['cross_S6'] = table.zone&~table.previous_zone
        table['source_ready'] = np.isfinite(table[['R3','A14','Vbar20','Wstd']]).all(axis=1)&(table.A14>0)&(table.Vbar20>0)
        native.append(tagged(table,ticker))
        days = ctx['days'].copy();days.index.name = 'den'
        days['A20_defined'], days['Q0_defined'] = days.native_history>=21, days.native_history>=20
        common.append(tagged(days.reset_index(),ticker))
    return dict(source_native=pd.concat(native,ignore_index=True),source_common=pd.concat(common,ignore_index=True))


def central_result(market, name, *, cache=None, years=None, variant=None, models=None):
    if models is not None:raise ValueError('C112 model argument forbidden')
    strategy, mechanism, policy = definition(name,variant)
    if 'dni' not in market:
        raise ValueError('Missing financial calendar')
    calendar=pd.DatetimeIndex(market['dni'])
    if not len(calendar) or calendar.hasnans or not calendar.is_monotonic_increasing or calendar.has_duplicates:
        raise ValueError('Invalid financial calendar')
    market = prepare_market_boundary(market)
    if not market['bary'] or len(market['dni']) == 0:raise ValueError('Nonempty financial frame required')
    cache = SourceCache() if cache is None else cache
    generated = cache.source(market,strategy,policy)
    positions, parts = {}, {}
    for ticker,context in sorted(cache.contexts.items()):
        result = simulate(context,generated[ticker],name,variant=variant)
        positions[ticker] = result['position']
        for key,value in result.items():
            if isinstance(value,pd.DataFrame):parts.setdefault(key,[]).append(tagged(value,ticker))
    tables = assemble(market,positions)
    for key,values in parts.items():
        rows = [r for value in values for r in value.to_dict('records')]
        tables['trace_positions' if key == 'positions' else key] = frame(key,rows)
        if key != 'model_states' and 'ticker' not in tables['trace_positions' if key == 'positions' else key]:
            raise ValueError('Publication lost ticker')
    tables.update(context_tables(cache))
    tables['source_calendar'] = pd.DataFrame(dict(date=pd.DatetimeIndex(market['dni'])))
    raw = {t:b[[k for k in SOURCE_FIELDS if k in b]] for t,b in sorted(market['bary'].items())}
    view = dict(tables=tables,market=market,metadata=dict(policy_id=policy,
        mode=('SHAPE','FULLBAR','RETEST')[mechanism-1],variant=policy.split(':')[2] if len(policy.split(':'))==3 else 'CENTRE',
        fit_requests=0,teacher_requests=0,trained_heads=0,
        policy_years=list(years) if years is not None else sorted({d.year for d in pd.DatetimeIndex(market['dni']) if d.year>=2015}),
        source_digest=digest(raw),source_cache_digest=cache.input_key,cache_owners=dict(cache.owner),
        input_bar_inventory=input_inventory(market),input_arrays=input_proof(market),source_fields=list(SOURCE_FIELDS),
        source_raw_table='positions',book='own frozen107 linear day/trade/W5 and metrics; no native money calls'))
    rate_evidence(view)
    return dict(views={'primary':view})
