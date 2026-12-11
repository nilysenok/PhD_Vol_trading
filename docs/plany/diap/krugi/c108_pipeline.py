"""C108 six continuous policies; canonical ETL/I/P/ST are explicit shared boundaries."""
import pandas as pd
from c104_book import assemble, tagged, book_summary, score_result
from c107_book import prepare_market_boundary
from c105_book import control_result as generic_controls, input_inventory, rate_evidence
from c108_context import prepare_market
from c108_paper import paper_samples
from c108_continuation import continuation_samples
from c108_training import annual
from c108_execution import execute
from c108_persistence import persisted, model_tables, calendar_table
from c108_spec import parameter_for


def execution_tables(executed):
    keys = ('ledger', 'campaigns', 'decisions', 'states', 'model_predictions', 'ranks')
    return {key: persisted(pd.concat([tagged(persisted(value[key]), ticker)
                            if 'ticker' not in value[key] else persisted(value[key])
                            for ticker, value in executed.items()], ignore_index=True))
            for key in keys}


def opportunities(samples, parameter):
    table = samples.copy()
    table['model_year'] = pd.to_datetime(table.signal_time).dt.year
    table['parameter'] = parameter
    return table


def evidence_tables(market, paper, nodes, fits, clocks, executed, name):
    positions = {ticker: value['position'] for ticker, value in executed.items()}
    tables = assemble(market, positions)
    tables.update(execution_tables(executed))
    tables.update(opportunities=persisted(clocks), events=persisted(clocks),
        paper_campaigns=persisted(paper['samples']), paper_days=paper['paper_days'],
        paper_ledger=paper['paper_ledger'], source_calendar=calendar_table(market),
        continuation_nodes=nodes['nodes'], continuation_exit_days=nodes['node_exit_days'])
    tables.update(model_tables(paper['samples'], fits, name, nodes['nodes']))
    return {key: persisted(frame) for key, frame in tables.items()}, positions


def central_result(market, name, *, parameter=None, ablation=False, years=None):
    parameter = parameter_for(name, parameter)
    market = prepare_market_boundary(market)
    if len(market['bary']) != 17:
        raise ValueError('C108 production policy requires exactly17 tickers')
    context = prepare_market(market['bary'], market['dni'])
    years = sorted({int(x) for x in (market['dni'].year if years is None else years) if int(x) >= 2015})
    if not years:
        raise ValueError('Caller must supply at least one target policy year>=2015')
    paper = paper_samples(market, name, context=context)
    nodes = continuation_samples(market, name, paper) if name.endswith('-3') else dict(
        nodes=pd.DataFrame(), node_exit_days=pd.DataFrame())
    fits = annual(paper['samples'], name, nodes=nodes['nodes'], years=years, ablation=ablation)
    clocks = opportunities(paper['samples'], parameter)
    executed = execute(context['bars'], clocks, fits, name, feature_context=context,
        parameter=parameter, ablation=ablation, annual_rates=market['stavka'])
    tables, positions = evidence_tables(market, paper, nodes, fits, clocks, executed, name)
    availability = {ticker: dict(raw_bars=len(raw),
        opportunities=int((clocks.ticker == ticker).sum()), actual_campaigns=len(executed[ticker]['campaigns']))
        for ticker, raw in market['bary'].items()}
    view = dict(tables=tables, market=market, metadata=dict(name=name, parameter=parameter,
        ablation=bool(ablation), availability=availability, potential_events='fixed noon pool plus passive CONT nodes',
        policy_years=years, input_bar_inventory=input_inventory(market),
        frame_summary=book_summary(market, positions, tables['dni']),
        teacher='isolated whole RETURN, nominal/duration, paired same-entry KEEP/EXIT',
        model='integer depth2 residual boosting32; no forecast variance',
        book='unchanged I/P/ST linear position-series, size1'))
    if 'c105_rate_evidence' in market:
        rate_evidence(view)
    else:
        view['metadata']['rate_evidence'] = 'notprovided_synthetic_unqualified; not valid real-R input proof'
    return dict(views={'primary': view})


def control_result(full, standard, original, operation):
    result = generic_controls(full, standard, original, operation)
    for view in result['views'].values():
        view['tables']['source_calendar'] = calendar_table(view['market'])
    return result
