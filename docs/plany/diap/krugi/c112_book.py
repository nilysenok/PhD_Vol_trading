"""C112 native-source callbacks and declared unchanged canonical money boundary."""
import hashlib
from pathlib import Path
import pandas as pd
from c102_provenance import digest
from c104_provenance import source_closure, sha
from c104_book import assemble, book_summary, score_result
from c106_book import control_result as generic_controls, input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c112_source import prepare, generate
from c112_spec import specification, SOURCE_FIELDS
from c112_execution import simulate
from c112_persistence import concat, empty_models
from c109_inputs import input_proof


def tagged(table, ticker):
    result = table.copy()
    if 'ticker' not in result:
        result.insert(0, 'ticker', ticker)
    elif len(result) and not result.ticker.eq(ticker).all():
        raise ValueError('C112 evidence ticker changed')
    return result


class SourceCache:
    """Populate only inside owning callback START; no shared actual actor state."""
    def __init__(self):
        self.contexts, self.events, self.owner = {}, {}, {}
        self.input_key = None

    def source(self, market, strategy, callback):
        code = {str(p): sha(p) for p in source_closure([Path(__file__)])}
        selected = {k: v for k, v in market.items() if k != 'klyuch'}
        key = digest(dict(selected=selected, code=code))
        if self.input_key is not None and key != self.input_key:
            raise ValueError('C112 source cache inputs/code/units/rates changed')
        self.input_key = key
        if not self.contexts:
            self.contexts = {t: prepare(raw, t) for t, raw in sorted(market['bary'].items())}
        if strategy not in self.events:
            self.events[strategy] = {t: generate(ctx, strategy) for t, ctx in self.contexts.items()}
            self.owner[strategy] = callback
        return self.events[strategy]


def context_tables(cache, generated):
    native, common = [], []
    for ticker, context in sorted(cache.contexts.items()):
        native.append(tagged(generated[ticker]['aux']['native_state'], ticker))
        values = context['days'].copy()
        values.index.name = 'den'
        common.append(tagged(values.reset_index(), ticker))
    return dict(source_native=concat(native), source_common=concat(common))


def primary_tables(market, name, cache, variant=None):
    op = specification(name, variant)
    generated = cache.source(market, op['strategy'], op['policy_id'])
    positions, parts = {}, {}
    for ticker, context in sorted(cache.contexts.items()):
        try:
            result = simulate(context, generated[ticker], name, variant=variant)
        except BaseException as error:
            error.c112_partial_ticker = ticker
            raise
        positions[ticker] = result['position']
        for key, value in result.items():
            if isinstance(value, pd.DataFrame) and key != 'model_states':
                parts.setdefault('trace_positions' if key == 'positions' else key, []).append(tagged(value, ticker))
    tables = assemble(market, positions)
    tables.update({key: concat(value) for key, value in parts.items()})
    tables.update(context_tables(cache, generated))
    tables['model_states'] = empty_models()
    tables['source_calendar'] = pd.DataFrame(dict(date=pd.DatetimeIndex(market['dni'])))
    return tables, positions


def central_result(market, name, *, variant=None, years=None, cache=None, models=None):
    if models is not None:
        raise ValueError('C112 unexpected model body/argument')
    op = specification(name, variant)
    if not market['bary'] or 'dni' not in market or len(market['dni']) == 0:
        raise ValueError('C112 requires nonempty observed financial frame')
    observed = pd.DatetimeIndex(sorted(set().union(*(
        set(pd.DatetimeIndex(b.vremya).normalize().unique()) for b in market['bary'].values()))))
    if not observed.equals(pd.DatetimeIndex(market['dni'])):
        raise ValueError('C112 incomplete financial calendar')
    market = prepare_market_boundary(market)
    cache = SourceCache() if cache is None else cache
    tables, positions = primary_tables(market, name, cache, variant)
    raw = {t: b[[k for k in SOURCE_FIELDS if k in b]] for t, b in sorted(market['bary'].items())}
    inventory = input_inventory(market)
    view = dict(tables=tables, market=market, metadata=dict(policy_id=op['policy_id'],
        mode=op['mode'], variant=op['variant'], fit_requests=0, teacher_requests=0, trained_heads=0,
        policy_years=sorted(set(int(y) for y in (years if years is not None else pd.DatetimeIndex(market['dni']).year) if y >= 2015)),
        input_bar_inventory=inventory, input_arrays=input_proof(market),
        source_digest=digest(raw), source_cache_digest=cache.input_key,
        cache_owners=dict(cache.owner), source_fields=list(SOURCE_FIELDS),
        source_id='B0|strategy|ticker|close_end ISO', source_raw_table='positions',
        potential_events='complete first native volume-qualified events before admission',
        frame_summary=book_summary(market, positions, tables['dni']),
        book='unchanged canonical I/P/ST; actual abs-delta fees; whole-series W5'))
    rate_evidence(view)
    return dict(views={'primary': view})


def control_result(full, standard, original, operation):
    result = generic_controls(full, standard, original, operation)
    for view in result['views'].values():
        market = prepare_market_boundary(view['market'])
        view['metadata']['input_arrays'] = input_proof(market)
        view['tables']['source_calendar'] = pd.DataFrame(dict(date=pd.DatetimeIndex(market['dni'])))
    return result
