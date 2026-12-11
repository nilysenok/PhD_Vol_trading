"""Lazy C110 callbacks and unchanged monetary/control boundaries."""
import hashlib
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c104_book import assemble, book_summary, score_result
from c106_book import control_result, input_inventory, rate_evidence
from c107_book import prepare_market_boundary
from c110_execution import simulate
from c110_models import fit_years
from c110_papers import make_papers
from c110_persistence import model_tables
from c110_source import prepare, generate
from c110_spec import centre, SOURCE_FIELDS
from c104_provenance import selected_digest
from c110_facts import teacher_fingerprint

def tagged(table, ticker):
    result = table.copy()
    if 'ticker' not in result:
        result.insert(0, 'ticker', ticker)
    elif len(result) and not (result.ticker == ticker).all():
        raise ValueError('Trace ticker differs from source context')
    return result


class SourceCache:
    """Instantiate freely; populate only inside a durable callback START."""
    def __init__(self):
        self.contexts, self.events, self.teachers, self.owner = {}, {}, {}, {}
        self.input_key = None
        self.teacher_key = None

    def source(self, market, strategy, callback):
        key = selected_digest({t: raw[[x for x in SOURCE_FIELDS if x in raw]]
                               for t, raw in sorted(market['bary'].items())})
        if self.input_key is not None and self.input_key != key:
            raise ValueError('Immutable source cache reused for different inputs')
        self.input_key = key
        if not self.contexts:
            self.contexts = {t: prepare(raw, t) for t, raw in sorted(market['bary'].items())}
        if strategy not in self.events:
            self.events[strategy] = {t: generate(ctx, strategy) for t, ctx in self.contexts.items()}
            self.owner['source_'+strategy] = callback
        return self.events[strategy]

    def teacher(self, market, strategy, callback):
        events = self.source(market, strategy, callback)
        key = teacher_fingerprint(self.input_key, market['stavka'], market['dni'])
        if self.teacher_key is not None and key != self.teacher_key:
            raise ValueError('Immutable teacher cache rate/calendar inputs changed')
        self.teacher_key = key
        if strategy not in self.teachers:
            self.teachers[strategy] = make_papers(self.contexts, events, market['stavka'],
                calendar=market['dni'], strategy=strategy)
            self.owner['teacher_'+strategy] = callback
        return self.teachers[strategy]


def context_tables(cache, generated):
    native, common = [], []
    for ticker, context in sorted(cache.contexts.items()):
        native.append(tagged(generated[ticker]['aux']['native_state'], ticker))
        dates = context['days'].copy()
        dates.index.name = 'den'
        common.append(tagged(dates.reset_index(), ticker))
    return dict(source_native=pd.concat(native, ignore_index=True),
                source_common=pd.concat(common, ignore_index=True))


def primary_tables(market, name, cache, years=None):
    strategy, mechanism = name[:2], centre(name)['mechanism']
    generated = cache.source(market, strategy, name)
    papers, snapshots = None, {}
    if mechanism != 3:
        papers = cache.teacher(market, strategy, name)
        if years is None:
            years = sorted(set(int(x) for x in pd.DatetimeIndex(market['dni']).year if x >= 2015))
        snapshots = fit_years(papers['samples'], name, years)
    positions, parts = {}, {}
    for ticker, context in sorted(cache.contexts.items()):
        executed = simulate(context, generated[ticker], name, snapshots)
        positions[ticker] = executed['position']
        for key, value in executed.items():
            if isinstance(value, pd.DataFrame):
                parts.setdefault('trace_positions' if key == 'positions' else key, []).append(tagged(value, ticker))
    tables = assemble(market, positions)
    tables.update({key: pd.concat(value, ignore_index=True) for key, value in parts.items()})
    tables.update(context_tables(cache, generated))
    tables['model_states'] = model_tables(snapshots)
    if papers is not None:
        tables.update(papers)
    return tables, snapshots, positions


def central_result(market, name, cache=None, years=None):
    centre(name)
    market = prepare_market_boundary(market)
    cache = SourceCache() if cache is None else cache
    tables, snapshots, positions = primary_tables(market, name, cache, years)
    inventory = input_inventory(market)
    source_sha = hashlib.sha256(canonical({key: value for key, value in inventory.items()}).encode()).hexdigest()
    view = dict(tables=tables, market=market, metadata=dict(input_bar_inventory=inventory,
        source_id='B0|strategy|ticker|close_end ISO', source_raw_table='positions',
        potential_events='complete first native volume-qualified events before admission',
        b0='UNKNOWN standalone source-event adapter; not complete1734/355',
        model_snapshot_ids={str(y): value['model_id'] for y, value in snapshots.items()},
        cache_owners=dict(cache.owner), teacher_input_digest=cache.teacher_key if snapshots else None,
        shared_context_id=source_sha,
        source_fields=list(SOURCE_FIELDS), source_digest=cache.input_key,
        modes=tables['modes']['mode'].value_counts().to_dict() if 'mode' in tables['modes'] else {},
        frame_summary=book_summary(market, positions, tables['dni']),
        book='unchanged I/P/ST linear contract unit; fees on actual abs delta; whole-series W5'))
    rate_evidence(view)
    return dict(views={'primary': view})
