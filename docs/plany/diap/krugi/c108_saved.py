"""C108 saved-only evidence checks. No external ETL, fit or strategy replay."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical
from c104_reproduce import verify_production as generic_inventory
from c105_spec import GOALS
from c105_savedrates import archived_actions, verify_rate_view
from c105_rates import VIEW, BASE_VERSION
from c108_stage import MODEL, MONEY
from c108_spec import R_YEARS
from c108_saved_models import annual_models, verify_predictions
from c108_saved_teacher import verify_teacher


def load_tables(root, view, keys):
    artifacts = view['artifacts']
    missing = set(keys)-set(artifacts)
    if missing:
        raise ValueError('Missing required C108 saved tables: '+str(sorted(missing)))
    return {key: pd.read_parquet(within(root, artifacts[key]['path'])) for key in keys}


def source_proof(root, provenance, events, require_real):
    real = require_real or 'authorization' in provenance
    if not real:
        if provenance.get('synthetic') is not True:
            raise ValueError('Unqualified input proof is allowed only for explicit synthetic stages')
        return None
    if provenance.get('round') != 'C108' or provenance.get('paper_namespace') != 'counterfactual_unit_excess':
        raise ValueError('C108 actual input/teacher proof missing')
    if provenance['target_csv']['values'] != GOALS:
        raise ValueError('Saved goal values differ from unchanged preregistration')
    if provenance.get('policy_years') != list(R_YEARS):
        raise ValueError('Actual R driver must declare the seven fixed development years')
    snapshots = [x['artifacts'] for x in events if x['status'] == 'SOURCE_SNAPSHOTS']
    if len(snapshots) != 1:
        raise ValueError('Actual C108 RUN needs exactly one source snapshot inventory')
    expected = dict(provenance['code_sha256'], **provenance['contract_sha256'])
    actual = snapshots[0]
    if set(actual) != set(expected)|{'synthetic_proof'}:
        raise ValueError('Current combined code/contracts not completely archived')
    for path, digest in expected.items():
        if actual[path]['sha256'] != digest:
            raise ValueError('Archived source differs from selected provenance')
    auth = json.loads(within(root, actual['synthetic_proof']['path']).read_text())
    if canonical(auth) != canonical(provenance['authorization']):
        raise ValueError('Archived authorization differs from actual RUN')
    proof = auth['synthetic']
    if proof.get('status') != 'PASS':
        raise ValueError('Archived synthetic proof is not PASS')
    for path, digest in provenance['code_sha256'].items():
        if proof.get('code_sha256', {}).get(path) != digest:
            raise ValueError('Executed source was not bound by independent proof')
    for path, digest in provenance['contract_sha256'].items():
        if proof.get('contract_sha256', {}).get(path) != digest:
            raise ValueError('Executed contract was not bound by independent proof')
    if provenance.get('numpy_version') != np.__version__ or provenance.get('pandas_version') != pd.__version__:
        raise ValueError('Canonical financial environment differs from saved source proof')
    return archived_actions(root, provenance, actual)


def input_arrays(tables, view, real):
    positions = tables['positions']
    if positions.ticker.nunique() != 17:
        raise ValueError('C108 needs full arrays for17 tickers')
    values = positions.position.to_numpy(dtype=float)
    if not np.isfinite(values).all() or not np.isin(values, (0., 1.)).all():
        raise ValueError('C108 candidate positions must be finite unit long0/1')
    warmup = pd.to_datetime(positions.vremya) < pd.Timestamp('2015-01-01')
    if np.any(values[warmup.to_numpy()] != 0.):
        raise ValueError('C108 real warmup positions before2015 must be flat')
    inventory = view.get('metadata', {}).get('input_bar_inventory')
    if real and (inventory is None or len(inventory) != 17):
        raise ValueError('Actual C108 full-input row/time SHA inventory absent')
    for ticker, frame in positions.groupby('ticker', sort=False):
        if not np.array_equal(frame.bar.to_numpy(), np.arange(len(frame))):
            raise ValueError('Actual full-array bar inventory is incomplete')
        if inventory is not None:
            expected = inventory[ticker]
            digest = hashlib.sha256(pd.DatetimeIndex(frame.vremya).asi8.astype('<i8').tobytes()).hexdigest()
            if len(frame) != expected['rows'] or digest != expected['time_sha256']:
                raise ValueError('Saved raw timestamp/input coverage mismatch')


def candidate_semantics(root, view, name, real):
    tables = load_tables(root, view, MONEY|MODEL)
    input_arrays(tables, view, real)
    positions = tables['positions'].sort_values(['ticker', 'bar']).reset_index(drop=True)
    states = tables['states'].sort_values(['ticker', 'bar']).reset_index(drop=True)
    if len(positions) != len(states) or not positions[['ticker', 'bar']].equals(states[['ticker', 'bar']]):
        raise ValueError('Actual decision-state coverage differs from full raw arrays')
    if not np.array_equal(positions.position.to_numpy(), states.position.to_numpy()):
        raise ValueError('Actual state positions differ from monetary book')
    if not (pd.to_datetime(positions.vremya)+pd.Timedelta(minutes=10) == pd.to_datetime(states.timestamp)).all():
        raise ValueError('States are not closed-bar available')
    calendar = tables['source_calendar']
    rates = tables['rate'].set_index('date').rate.reindex(pd.DatetimeIndex(calendar.date)).to_numpy()
    if not np.array_equal(rates, calendar.annual_rate.to_numpy()):
        raise ValueError('Teacher and actual money use different nominal rates')
    opportunities, paper = tables['opportunities'], tables['paper_campaigns']
    if (opportunities.sample_id.duplicated().any() or set(opportunities.sample_id) != set(paper.sample_id)
            or opportunities.duplicated(['ticker', 'signal_time']).any()):
        raise ValueError('Paper/opportunity clock inventory omitted or duplicated')
    if not pd.to_datetime(opportunities.signal_time).dt.hour.eq(12).all():
        raise ValueError('Opportunity escaped fixed noon clock')
    verify_teacher(tables, name)
    years = view.get('metadata', {}).get('policy_years')
    if years is None or (real and years != list(R_YEARS)):
        raise ValueError('Caller policy-year evidence absent or differs from R driver')
    models = annual_models(tables, name, years, view.get('metadata', {}).get('ablation', False))
    verify_predictions(tables, models, name, view.get('metadata', {}).get('ablation', False))
    verify_ledger(tables)
    return dict(model_years=len(years), paper_records=len(paper), predictions=len(tables['model_predictions']))


def verify_ledger(tables):
    ledger, positions = tables['ledger'], tables['positions']
    if ledger.empty:
        if positions.position.ne(0).any():
            raise ValueError('Nonzero actual positions lack fill ledger')
        return
    for ticker, frame in positions.groupby('ticker'):
        frame = frame.sort_values('bar')
        value = frame.position.to_numpy(float)
        old = np.r_[0., value[:-1]]
        changed = np.flatnonzero(value != old)
        stored = ledger[ledger.ticker == ticker].sort_values('bar')
        if not np.array_equal(stored.bar.to_numpy(), changed):
            raise ValueError('Actual transition inventory differs from full position series')
        if (not np.array_equal(stored.x.to_numpy(float), value[changed])
                or not np.array_equal(stored.old_x.to_numpy(float), old[changed])
                or not np.array_equal(stored.fee.to_numpy(float), .0005*np.abs(value[changed]-old[changed]))):
            raise ValueError('Actual fill sizes/fees differ from contract changes')


def verify_production(root, checked, require_real=False):
    root = Path(root)
    generic_inventory(root, checked)
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    actions = source_proof(root, provenance, events, require_real)
    real = actions is not None
    reports = {}
    for event in events:
        if event['status'] != 'SUCCESS':
            continue
        manifest = json.loads(within(root, event['manifest']).read_text())
        for key, view in manifest['views'].items():
            if real:
                expected = BASE_VERSION if key in ('original_unmasked_standard', 'original_cut_standard') else VIEW
                verify_rate_view(root, view, expected, provenance, actions)
            if not event['name'].startswith('control_'):
                reports[event['name']] = candidate_semantics(root, view, event['name'], real)
    return dict(status='PASS', scope='actual_selected_inputs' if real else 'synthetic_injected_inputs',
                counts=reports, fit_calls=0, external_market_calls=0,
                optimal_split_proof='independent full fit comparison; saved audit checks chosen-node arithmetic only')

