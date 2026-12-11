"""C109 pure-input six-centre pipeline with explicit unchanged canonical money."""
import numpy as np
import pandas as pd
import hashlib
from pathlib import Path
from c102_provenance import digest, dependencies
from c104_book import tagged, book_summary
from c107_book import assemble, score_result, prepare_market_boundary
from c105_book import control_result as generic_controls, input_inventory, rate_evidence
from c107_context import prepare_market
from c109_spec import parameter_for
from c109_paper import paper_samples
from c109_training import train_schedule
from c109_execution import execute
from c109_persistence import persisted, model_tables, calendar_table
from c109_inputs import input_proof


def opportunities(samples, parameter):
    columns = ['sample_id', 'ticker', 'day', 'signal_bar', 'signal_time', 'ready', 'reason',
        'primitive_ready', 'joint_ready', 'eligible', 'anchor', 'lower', 'target', 'deadline_days',
        'A', 'P', 'S2', 'C', 'W', 'Q0', 'peer_ids', 'peer_details',
        *[f'x{i}' for i in range(8)], *[f'b{i}' for i in range(8)]]
    result = samples[columns].copy()
    result['parameter'] = parameter
    return result


def execution_tables(executed):
    keys = ('ledger', 'campaigns', 'decisions', 'states', 'model_predictions', 'ranks')
    tables = {key: persisted(pd.concat([tagged(persisted(value[key]), ticker)
        if 'ticker' not in value[key] else persisted(value[key])
        for ticker, value in executed.items()], ignore_index=True)) for key in keys}
    columns = dict(ledger=['ticker', 'bar', 'timestamp', 'old_x', 'x', 'delta_x', 'fee', 'reason',
        'signal_bar', 'campaign', 'model_id', 'fit_cutoff'],
        campaigns=['ticker', 'campaign', 'entry_bar', 'exit_bar', 'entry', 'exit', 'exit_reason',
            'status', 'model_id', 'model_sha256', 'fit_id', 'fit_cutoff', 'model_year', 'group',
            'signal_bar', 'signal_time', 'sample_id', 'lower', 'target', 'deadline_days', 'cap'],
        decisions=['ticker', 'bar', 'phase', 'clock', 'action', 'model_id', 'fit_cutoff', 'score_ticks'],
        model_predictions=['ticker', 'year', 'fit_cutoff', 'fit_id', 'model_id', 'group', 'head', 'role',
            'clock', 'score_ticks', *[f'b{i}' for i in range(8)]])
    for key, fields in columns.items():
        if tables[key].empty:
            tables[key] = persisted(pd.DataFrame(columns=fields))
    return tables


def context_for(market, cache):
    selected = {key: market[key] for key in ('bary', 'dni', 'stavka', 'bumagi') if key in market}
    sources = dependencies({Path(__file__).resolve()})
    code = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(sources)}
    key = digest(dict(selected=selected, code=code))
    if cache.get('key') != key:
        cache.clear()
        cache.update(key=key, context=prepare_market(market['bary'], market['dni']))
    return cache['context']


def central_result(market, name, *, parameter=None, ablation=False, years=None, cache=None):
    parameter = parameter_for(name, parameter)
    market = prepare_market_boundary(market)
    if len(market['bary']) != 17:
        raise ValueError('C109 primary pipeline requires exactly17 fixed tickers')
    cache = {} if cache is None else cache
    context = context_for(market, cache)
    years = sorted(set(int(x) for x in (market['dni'].year if years is None else years) if int(x) >= 2015))
    if not years:
        raise ValueError('At least one real-policy year>=2015 required')
    paper = paper_samples(market, name, parameter, context=context)
    samples = paper['samples']
    raw_times = np.concatenate([raw.vremya.to_numpy(dtype='datetime64[ns]')
                                for raw in context['bars'].values()])
    observed_times = pd.DatetimeIndex(np.unique(np.r_[raw_times, raw_times+np.timedelta64(10, 'm')]))
    schedule = train_schedule(samples, name, years, observed_times=observed_times,
                              parameter=parameter, ablation=ablation)
    clocks = opportunities(samples, parameter)
    executed = execute(context['bars'], clocks, schedule, name, ablation=ablation)
    positions = {ticker: value['position'] for ticker, value in executed.items()}
    tables = assemble(market, positions)
    tables.update(execution_tables(executed))
    tables.update(opportunities=clocks, events=clocks.copy(), paper_campaigns=samples,
        paper_days=paper['paper_days'], paper_ledger=paper['paper_ledger'], source_calendar=calendar_table(market))
    tables.update(model_tables(samples, schedule))
    tables = {key: persisted(frame) for key, frame in tables.items()}
    view = dict(tables=tables, market=market, metadata=dict(name=name, parameter=parameter,
        ablation=bool(ablation), policy_years=years, potential_events='one fixed noon per ticker/date',
        input_bar_inventory=input_inventory(market), frame_summary=book_summary(market, positions, tables['dni']),
        teacher='isolated UNITEXCESS and original-date nominal active-day utility',
        model='C109 weighted trees / paired return-utility / exact held-group ridge',
        book='unchanged I/P/ST linear position-series,size1',
        selected_cache_key=cache['key'], input_arrays=input_proof(market), bundle_states=len(schedule),
        head_states=sum(len(b['models']) for b in schedule),
        bundle_requests=sum(b['reason'] != 'not_requested' for b in schedule),
        model_requests=sum(len(b['models']) for b in schedule if b['reason'] != 'not_requested'),
        actual_trained_heads=sum(sum(m is not None for m in b['models'].values()) for b in schedule)))
    if 'c105_rate_evidence' in market:
        rate_evidence(view)
    else:
        view['metadata']['rate_evidence'] = 'notprovided_synthetic_unqualified; not valid real-R input proof'
    return dict(views={'primary': view})


def control_result(full, standard, original, operation):
    result = generic_controls(full, standard, original, operation)
    for view in result['views'].values():
        view['tables']['source_calendar'] = calendar_table(view['market'])
        view['metadata']['input_arrays'] = input_proof(view['market'])
    return result
