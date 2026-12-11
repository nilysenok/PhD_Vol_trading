"""C107 six-policy pipeline, explicit old finance/ETL boundary, no import I/O."""
import numpy as np
import pandas as pd
from c104_book import tagged, book_summary
from c107_book import assemble, score_result, prepare_market_boundary
from c105_book import control_result as generic_controls, input_inventory, rate_evidence
from c107_context import prepare_market
from c107_paper import paper_samples
from c107_training import fit_year
from c107_models import bin_features, predict_integer
from c107_execution import execute
from c107_persistence import persisted, model_tables, calendar_table
from c107_spec import parameter_for


def transform_samples(samples, name, ablation):
    samples = samples.copy()
    if ablation and not name.endswith('-3'):
        columns = ('x3', 'x5') if name.endswith('-1') else ('x5', 'x6')
        samples.loc[samples.ready.astype(bool), list(columns)] = 0.
        chosen = samples.ready.astype(bool)
        if chosen.any():
            bins = bin_features(samples.loc[chosen, [f'x{i}' for i in range(8)]].to_numpy(float))
            for i in range(8):
                samples.loc[chosen, f'b{i}'] = bins[:, i]
    return samples


def opportunities(samples, fits, parameter):
    columns = ['sample_id', 'ticker', 'day', 'signal_bar', 'signal_time', 'ready', 'reason',
        'primitive_ready', 'joint_ready', 'eligible', 'anchor', 'lower', 'target', 'deadline_days',
        'A', 'P', 'S2', 'C', 'W', 'Q0', 'peer_ids', 'peer_details',
        *[f'x{i}' for i in range(8)], *[f'b{i}' for i in range(8)]]
    table = samples[columns].copy()
    table['model_year'] = pd.to_datetime(table.signal_time).dt.year
    table['score_ticks'] = pd.Series([None]*len(table), dtype=object)
    table['parameter'] = parameter
    for year, fit in fits.items():
        chosen = (table.model_year == year)&table.ready.astype(bool)
        if fit['valid'] and chosen.any():
            bins = table.loc[chosen, [f'b{i}' for i in range(8)]].to_numpy(dtype=np.int64)
            table.loc[chosen, 'score_ticks'] = [str(x) for x in predict_integer(fit['model'], bins)]
    return table


def execution_tables(executed):
    keys = ('ledger', 'campaigns', 'decisions', 'states', 'model_predictions', 'ranks')
    return {key: persisted(pd.concat([tagged(persisted(value[key]), ticker)
                            if 'ticker' not in value[key] else persisted(value[key])
                            for ticker, value in executed.items()], ignore_index=True))
            for key in keys}


def central_result(market, name, *, parameter=None, ablation=False, years=None):
    parameter = parameter_for(name, parameter)
    market = prepare_market_boundary(market)
    if len(market['bary']) != 17:
        raise ValueError('C107 production policy requires exactly17 tickers')
    context = prepare_market(market['bary'], market['dni'])
    years = sorted({int(x) for x in (market['dni'].year if years is None else years) if int(x) >= 2015})
    if not years:
        raise ValueError('Caller must supply at least one target policy year>=2015')
    paper = paper_samples(market, name, parameter, context=context)
    samples = transform_samples(paper['samples'], name, ablation)
    fits = {year: fit_year(samples, name, year) for year in years}
    clocks = opportunities(samples, fits, parameter)
    executed = execute(context['bars'], clocks, fits, name, ablation=ablation)
    positions = {ticker: value['position'] for ticker, value in executed.items()}
    tables = assemble(market, positions)
    tables.update(execution_tables(executed))
    tables.update(opportunities=persisted(clocks), events=persisted(clocks),
        paper_campaigns=persisted(samples), paper_days=paper['paper_days'],
        paper_ledger=paper['paper_ledger'], source_calendar=calendar_table(market))
    tables.update(model_tables(samples, fits, name))
    tables = {key: persisted(frame) for key, frame in tables.items()}
    availability = {ticker: dict(raw_bars=len(raw),
        opportunities=int((clocks.ticker == ticker).sum()),
        actual_campaigns=len(executed[ticker]['campaigns'])) for ticker, raw in market['bary'].items()}
    view = dict(tables=tables, market=market, metadata=dict(name=name, parameter=parameter,
        ablation=bool(ablation), availability=availability, potential_events='fixed noon pool',
        policy_years=years,
        input_bar_inventory=input_inventory(market),
        frame_summary=book_summary(market, positions, tables['dni']),
        teacher='isolated whole-campaign UNIT EXCESS n-e*rf; not actual portfolio PnL',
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
