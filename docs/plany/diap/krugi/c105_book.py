"""C105 adapters to frozen generic full-array financial/artifact framework."""
import numpy as np
import pandas as pd
import hashlib
from c104_artifacts import canonical
from c104_book import assemble, tagged, book_summary, control_result as generic_controls, score_result


def input_inventory(market):
    return {ticker: dict(rows=len(b), time_sha256=hashlib.sha256(
        pd.DatetimeIndex(b.vremya).asi8.astype('<i8').tobytes()).hexdigest())
        for ticker, b in sorted(market['bary'].items())}


def control_result(full, standard, original, operation):
    result = generic_controls(full, standard, original, operation)
    result['metadata']['normalization'] = 'IRAO units + CBR effective-rate view; not isolated unit effect'
    for view in result['views'].values():
        view['metadata']['input_bar_inventory'] = input_inventory(view['market'])
        rate_evidence(view)
    return result


def rate_evidence(view):
    from c104_provenance import selected_digest
    market = view['market']
    schema = {}
    for key, series in market['c105_rate_evidence'].items():
        view['tables']['c105_'+key] = pd.DataFrame(dict(date=series.index, nominal_rate=series.to_numpy()))
        schema[key] = dict(name=series.name, index_name=series.index.name,
                           dtype=str(series.dtype), sha256=selected_digest(series))
    view['metadata'].update(rate_view_id=market['c105_rate_view'],
        rate_view_proof=market['c105_rate_proof'], rate_evidence_schema=schema)


def persisted(frame):
    """Nested policy snapshots use canonical JSON, not lossy Arrow inference."""
    out = frame.copy()
    for column in out.select_dtypes(include='object'):
        if any(isinstance(x, (dict, list, tuple, np.ndarray)) for x in out[column]):
            out[column] = out[column].map(lambda x: canonical(x)
                if isinstance(x, (dict, list, tuple, np.ndarray)) else x)
    return out


def central_result(market, name):
    from c105_context import prepare_basket
    from c105_events import generate_basket
    from c105_execution import simulate_basket
    raws = market['bary']
    contexts = prepare_basket(raws)
    generated = generate_basket(raws, name, contexts=contexts)
    executed = simulate_basket(raws, generated, name, contexts)
    positions = {t: item['position'] for t, item in executed.items()}
    tables = assemble(market, positions)
    pieces, availability = {}, {}
    for ticker in sorted(raws):
        journals = dict(generated[ticker], **{k: v for k, v in executed[ticker].items()
                                            if k not in ('position', 'positions')})
        for key, frame in journals.items():
            pieces.setdefault(key, []).append(tagged(persisted(frame), ticker))
        availability[ticker] = dict(raw_bars=len(raws[ticker]),
            events=len(generated[ticker]['events']), campaigns=len(executed[ticker]['campaigns']))
    tables.update({key: pd.concat(parts, ignore_index=True) for key, parts in pieces.items()})
    view = dict(tables=tables, market=market, metadata=dict(
        availability=availability, potential_events='complete',
        input_bar_inventory=input_inventory(market),
        paper_namespace='counterfactual_gross_price; never actual PnL',
        frozen_policy='canonical JSON in events/campaigns; fit cells/selected labels separate',
        frame_summary=book_summary(market, positions, tables['dni']),
        book='unchanged linear position-series, size1'))
    rate_evidence(view)
    return dict(views={'primary': view})
