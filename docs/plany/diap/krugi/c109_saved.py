"""C109 saved-only arithmetic/evidence audit. No ETL/fit/execute/E calls."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical, file_sha
from c104_reproduce import verify_production as generic_inventory
from c104_saved_money import helpers, close_number, WINDOW
from c105_spec import GOALS
from c105_savedrates import archived_actions, verify_rate_view
from c105_rates import VIEW, BASE_VERSION
from c109_spec import R_YEARS, GROUPS
from c109_stage import MONEY, MODEL, NINE
from c109_inputs import verify_input_proof
from c109_provenance import environment, ROOT, contracts, combined_sources
from c109_saved_teacher import verify_teacher
from c109_saved_models import verify_schedule
from c109_saved_predictions import verify_predictions
from c109_saved_actions import verify_actions
from c109_saved_features import verify_features


def load_tables(root, view, keys):
    artifacts = view['artifacts']
    missing = set(keys)-set(artifacts)
    if missing:
        raise ValueError('Missing required C109 evidence: '+str(sorted(missing)))
    return {key: pd.read_parquet(within(root, artifacts[key]['path'])) for key in keys}


def source_proof(root, provenance, events, require_real):
    real = require_real or 'authorization' in provenance
    if not real:
        if provenance.get('synthetic') is not True:
            raise ValueError('Unqualified input proof requires explicit synthetic stage')
        return None
    if (provenance.get('round') != 'C109' or provenance.get('paper_namespace') !=
            'c109_counterfactual_unit_excess_and_day_utility'):
        raise ValueError('Actual C109 input/teacher proof missing')
    if provenance['target_csv']['values'] != GOALS or provenance.get('policy_years') != list(R_YEARS):
        raise ValueError('Actual C109 goals/seven R policy years differ')
    inventories = [x['artifacts'] for x in events if x['status'] == 'SOURCE_SNAPSHOTS']
    if len(inventories) != 1:
        raise ValueError('Actual RUN needs exactly one immutable source inventory')
    expected = dict(provenance['code_sha256'], **provenance['contract_sha256'])
    code = {str(path.relative_to(ROOT)) for path in combined_sources()}
    facts = {str(path.relative_to(ROOT)) for path in contracts()}
    if set(provenance['code_sha256']) != code or set(provenance['contract_sha256']) != facts:
        raise ValueError('Executed source/fact closure differs from current qualified verifier')
    actual = inventories[0]
    if set(actual) != set(expected)|{'synthetic_proof'}:
        raise ValueError('Combined executed source/contracts not completely archived')
    if any(actual[path]['sha256'] != sha for path, sha in expected.items()):
        raise ValueError('Archived source differs from selected provenance')
    if any(file_sha(ROOT/path) != sha for path, sha in expected.items()):
        raise ValueError('Current qualified source/fact bytes differ from executed snapshots')
    auth = json.loads(within(root, actual['synthetic_proof']['path']).read_text())
    if canonical(auth) != canonical(provenance['authorization']):
        raise ValueError('Archived GO/proof differs from actual RUN')
    proof = auth['synthetic']
    if proof.get('status') != 'PASS':
        raise ValueError('Archived independent proof is not PASS')
    for kind in ('code_sha256', 'contract_sha256'):
        if any(proof.get(kind, {}).get(path) != sha for path, sha in provenance[kind].items()):
            raise ValueError('Executed source/contract was not bound by independent proof')
    if provenance.get('environment') != environment() or proof.get('environment') != environment():
        raise ValueError('Canonical numeric environment missing/changed')
    return archived_actions(root, provenance, actual)


def money_auxiliary(tables, metrics):
    if not NINE.issubset(metrics):
        raise ValueError('Saved nine ancillary financial metrics missing')
    P, _ = helpers()
    rate = pd.Series(tables['rate'].rate.to_numpy(), index=pd.DatetimeIndex(tables['rate'].date))
    recomputed = P.pokazateli(tables['dni'], rate, WINDOW, sorted(tables['positions'].ticker.unique()))
    for key in NINE:
        close_number(recomputed[key], metrics[key], 'ancillary '+key)


def input_arrays(tables, view, real):
    positions, calendar = tables['positions'], tables['source_calendar']
    if positions.ticker.nunique() != 17:
        raise ValueError('C109 primary needs full arrays for17 tickers')
    if real and set(positions.ticker.unique()) != {t for group in GROUPS for t in group}:
        raise ValueError('Actual C109 ticker set differs from fixed17')
    values = positions.position.to_numpy(float)
    if not np.isfinite(values).all() or not np.isin(values, (0., 1.)).all():
        raise ValueError('Candidate actual positions must be finite unit long0/1')
    if np.any(values[(pd.to_datetime(positions.vremya) < pd.Timestamp('2015-01-01')).to_numpy()] != 0):
        raise ValueError('Actual2014 must remain flat')
    for ticker, raw in positions.groupby('ticker', sort=False):
        if not np.array_equal(raw.bar.to_numpy(), np.arange(len(raw))):
            raise ValueError('Full raw array bar coverage is incomplete')
    proof = view['metadata'].get('input_arrays')
    if proof is None:
        raise ValueError('Selected raw/schema/rate/calendar proof absent')
    verify_input_proof(positions, proof, rates=tables['rate'], calendar=calendar)
    rate = tables['rate'].set_index('date').rate.reindex(pd.DatetimeIndex(calendar.date)).to_numpy()
    if not np.array_equal(rate, calendar.annual_rate.to_numpy()):
        raise ValueError('Teacher and actual money use different nominal rates')


def clock_inventory(tables):
    opportunities, paper = tables['opportunities'], tables['paper_campaigns']
    if (paper.sample_id.duplicated().any() or opportunities.sample_id.duplicated().any()
            or set(paper.sample_id) != set(opportunities.sample_id)):
        raise ValueError('Paper/opportunity clock inventory omitted/duplicated IDs')
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(tables['positions'].den).unique()))
    expected = {(ticker, day+pd.Timedelta(hours=12)) for ticker in tables['positions'].ticker.unique()
                for day in dates if day.weekday() < 5}
    actual = [(row.ticker, pd.Timestamp(row.signal_time)) for row in opportunities.itertuples(index=False)]
    if len(actual) != len(expected) or set(actual) != expected:
        raise ValueError('Fixed own-noon pool lost or invented observed weekday records')
    if not pd.to_datetime(opportunities.day).dt.normalize().equals(pd.to_datetime(opportunities.signal_time).dt.normalize()):
        raise ValueError('Opportunity signal date differs from its fixed clock')


def candidate_semantics(root, view, name, real, feature_cache):
    tables = load_tables(root, view, MONEY|MODEL)
    input_arrays(tables, view, real)
    clock_inventory(tables)
    verify_features(tables, view, feature_cache)
    verify_teacher(tables, name)
    metadata = view['metadata']
    years = metadata.get('policy_years')
    if years is None or (real and years != list(R_YEARS)):
        raise ValueError('Caller policy-year evidence absent/differs from R driver')
    bundles = verify_schedule(tables, name, years, metadata['parameter'], metadata['ablation'])
    forecasts = verify_predictions(tables, bundles, name, metadata['parameter'], metadata['ablation'])
    verify_actions(tables, forecasts)
    if (metadata['bundle_states'] != len(bundles) or metadata['head_states'] != sum(len(b['models']) for b in bundles)
            or metadata['bundle_requests'] != sum(b['reason'] != 'not_requested' for b in bundles)
            or metadata['model_requests'] != sum(len(b['models']) for b in bundles if b['reason'] != 'not_requested')
            or metadata['actual_trained_heads'] != sum(sum(m is not None for m in b['models'].values()) for b in bundles)):
        raise ValueError('Declared request/no-fit/trained-head counts differ')
    return dict(model_requests=metadata['model_requests'], actual_trained_heads=metadata['actual_trained_heads'],
                paper_records=len(tables['paper_campaigns']), predictions=len(tables['model_predictions']))


def verify_production(root, checked, require_real=False):
    root = Path(root)
    generic_inventory(root, checked)
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    actions = source_proof(root, provenance, events, require_real)
    real, reports, feature_cache = actions is not None, {}, {}
    for event in events:
        if event['status'] != 'SUCCESS':
            continue
        manifest = json.loads(within(root, event['manifest']).read_text())
        for key, view in manifest['views'].items():
            tables = load_tables(root, view, MONEY|{'source_calendar'})
            proof = view.get('metadata', {}).get('input_arrays')
            if proof is None:
                raise ValueError('Every C109 money view needs selected-array proof')
            verify_input_proof(tables['positions'], proof, rates=tables['rate'], calendar=tables['source_calendar'])
            money_auxiliary(tables, view['metrics'])
            if real:
                expected = BASE_VERSION if key in ('original_unmasked_standard', 'original_cut_standard') else VIEW
                verify_rate_view(root, view, expected, provenance, actions)
                route = 'original' if key.startswith('original_') else 'standard' if key == 'normalized_cut_standard' else 'full'
                if canonical(proof) != canonical(provenance['input_arrays'][route]):
                    raise ValueError('View raw inputs differ from pre-callback selected provenance')
            if not event['name'].startswith('control_'):
                reports[event['name']] = candidate_semantics(root, view, event['name'], real, feature_cache)
    return dict(status='PASS', scope='actual_selected_inputs' if real else 'synthetic_injected_inputs',
        counts=reports, fit_calls=0, external_market_calls=0,
        optimal_split_proof='independent full fit; saved audit checks chosen-node arithmetic only')
