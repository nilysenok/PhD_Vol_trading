"""C106 complete-table adapters to unchanged finance; no history on import."""
import hashlib
import numpy as np
import pandas as pd
from c104_artifacts import canonical
from c104_book import assemble, book_summary, control_result as legacy_controls, score_result


def persisted(frame, ticker=None):
    out = frame.copy(deep=True)
    if ticker is not None:
        if 'ticker' in out:
            if not out.empty and not (out.ticker == ticker).all():
                raise ValueError('Mismatched source ticker')
        else:
            out.insert(0, 'ticker', ticker)
    for column in out.select_dtypes(include='object'):
        out[column] = out[column].map(lambda x: canonical(x)
            if isinstance(x, (dict, list, tuple, np.ndarray)) else x)
    return out


def input_inventory(market):
    return {ticker: dict(rows=len(bars), time_sha256=hashlib.sha256(
        pd.DatetimeIndex(bars.vremya).asi8.astype('<i8').tobytes()).hexdigest())
        for ticker, bars in sorted(market['bary'].items())}


def rate_evidence(view):
    from c104_provenance import selected_digest
    market, schema = view['market'], {}
    for key, series in market['c105_rate_evidence'].items():
        view['tables']['c105_'+key] = pd.DataFrame(dict(date=series.index, nominal_rate=series.to_numpy()))
        schema[key] = dict(name=series.name, index_name=series.index.name,
                           dtype=str(series.dtype), sha256=selected_digest(series))
    view['metadata'].update(rate_view_id=market['c105_rate_view'],
        rate_view_proof=market['c105_rate_proof'], rate_evidence_schema=schema)


def control_result(full, standard, original, operation):
    result = legacy_controls(full, standard, original, operation)
    result['metadata']['normalization'] = 'IRAO units + C105 CBR effective-rate view'
    for view in result['views'].values():
        view['metadata']['input_bar_inventory'] = input_inventory(view['market'])
        rate_evidence(view)
    return result


class SourceCache:
    """Lazily populated only INSIDE a durable centre START callback."""
    def __init__(self):
        self.contexts, self.sources = {}, {}

    def source(self, market, name):
        from c106_inputs import prepare
        from c106_spec import generate
        from c106_execution import simulate
        if name not in self.sources:
            items = {}
            for ticker, raw in sorted(market['bary'].items()):
                if ticker not in self.contexts:
                    self.contexts[ticker] = prepare(raw, ticker)
                generated = generate(raw, name, context=self.contexts[ticker], ticker=ticker)
                items[ticker] = dict(generated=generated,
                    standalone=simulate(raw, generated, 2015), shadow=simulate(raw, generated, 2014))
            self.sources[name] = items
        return self.sources[name]


def add_execution(pieces, execution, ticker, prefix=''):
    for key, frame in execution.items():
        if isinstance(frame, pd.DataFrame):
            pieces.setdefault(prefix+key, []).append(persisted(frame, ticker))


def source_tables(items):
    pieces = {}
    for ticker, item in sorted(items.items()):
        add_execution(pieces, item['standalone'], ticker)
        add_execution(pieces, item['shadow'], ticker, 'shadow_')
        for key, frame in item['generated']['aux'].items():
            pieces.setdefault('source_'+key, []).append(persisted(frame, ticker))
    return pieces


def mixture_tables(market, cache, strategy):
    from c106_score import alpha_days
    from c106_mixture import simulate
    first = cache.source(market, strategy+'-1')
    second = cache.source(market, strategy+'-2')
    campaigns = [pd.concat([x[t]['shadow']['campaigns'] for t in sorted(x)], ignore_index=True)
                 for x in (first, second)]
    dates = sorted(set(day for b in market['bary'].values() for day in b.den.unique()))
    alpha = alpha_days(*campaigns, dates)
    pieces, positions = {}, {}
    for ticker, raw in sorted(market['bary'].items()):
        result = simulate(raw, first[ticker]['shadow'], second[ticker]['shadow'], alpha)
        positions[ticker] = result['position']
        add_execution(pieces, result, ticker)
        for number, item in enumerate((first[ticker], second[ticker]), 1):
            add_execution(pieces, item['shadow'], ticker, f'expert{number}_')
            pieces.setdefault('events', []).append(persisted(
                item['generated']['events'].assign(expert=number), ticker))
    pieces['global_alpha'] = [persisted(alpha)]
    return pieces, positions


def central_result(market, name, cache=None):
    cache = SourceCache() if cache is None else cache
    if name.endswith('3'):
        pieces, positions = mixture_tables(market, cache, name[:2])
    else:
        items = cache.source(market, name)
        pieces = source_tables(items)
        positions = {t: item['standalone']['position'] for t, item in items.items()}
    tables = assemble(market, positions)
    for key, parts in pieces.items():
        # Preserve assembled OHLC/div full-array positions as the monetary evidence.
        tables['trace_positions' if key == 'positions' else key] = pd.concat(parts, ignore_index=True)
    view = dict(tables=tables, market=market, metadata=dict(
        input_bar_inventory=input_inventory(market), potential_events='complete',
        frame_summary=book_summary(market, positions, tables['dni']),
        book='unchanged linear log-net, partial whole-position series',
        execution_states='fresh standalone2015 and independent shadow2014',
        allocation_score='closed gross log-price minus shadow execution fees; not financial result'))
    rate_evidence(view)
    return dict(views={'primary': view})
