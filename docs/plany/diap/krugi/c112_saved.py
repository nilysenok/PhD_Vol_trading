"""C112 immutable saved-only source/witness/money audit; no strategy callbacks."""
import json
from pathlib import Path
import numpy as np
from c104_artifacts import verify, within, verify_table, canonical, file_sha
from c105_savedrates import archived_actions, verify_rate_view
from c105_rates import VIEW, BASE_VERSION
from c106_spec import GOALS
from c109_inputs import verify_input_proof
from c110_saved_money import verify_money
from c110_saved_source import verify_source
from c112_provenance import ROOT, fingerprint
from c112_spec import CENTRES, CONTROL_IDS, VIEWS, R_YEARS, specification
from c112_stage import MONEY, TRACE
from c112_store import path_component
from c112_summary import verify_summary
from c112_saved_trace import verify_trace


def source_proof(root, provenance, events, require_real):
    actual = require_real or 'authorization' in provenance
    if not actual:
        if provenance.get('synthetic') is not True:
            raise ValueError('C112 injected fixtures must explicitly declare synthetic inputs')
        return None
    expected = fingerprint(provenance['control_descriptors'])
    if provenance.get('round') != 'C112' or provenance.get('policy_years') != list(R_YEARS):
        raise ValueError('C112 actual round/policy years missing')
    if provenance['target_csv']['values'] != GOALS:
        raise ValueError('C112 actual primary goals changed')
    inventories = [x['artifacts'] for x in events if x['status'] == 'SOURCE_SNAPSHOTS']
    if len(inventories) != 1:
        raise ValueError('C112 requires one complete source inventory')
    values = dict(provenance['code_sha256'], **provenance['contract_sha256'])
    inventory = inventories[0]
    if set(inventory) != set(values)|{'synthetic_proof'}:
        raise ValueError('C112 archived source/facts/proof inventory incomplete')
    for key in ('code_sha256', 'contract_sha256', 'environment'):
        if provenance.get(key) != expected[key]:
            raise ValueError('C112 executed/current qualified closure/environment differs')
    if any(inventory[p]['sha256'] != sha or file_sha(ROOT/p) != sha for p, sha in values.items()):
        raise ValueError('C112 archive/live source/fact bytes differ')
    auth = json.loads(within(root, inventory['synthetic_proof']['path']).read_text())
    if canonical(auth) != canonical(provenance.get('authorization')):
        raise ValueError('C112 archive GO/proof differs from executed authorization')
    proof = auth['synthetic']
    if proof.get('status') != 'PASS' or proof.get('check', {}).get('returncode') != 0:
        raise ValueError('C112 archived generated proof did not pass')
    for key, value in expected.items():
        if proof.get(key) != value:
            raise ValueError('C112 archived proof no longer binds qualified source/facts')
    return archived_actions(root, provenance, inventory)


def typed(tables):
    from c112_persistence import INDEX, BOOL, TEXT
    import numbers
    for name in ('source_freeze', 'waiting', 'decisions', 'ledger', 'executions',
                 'campaigns', 'modes', 'instructions', 'trace_positions', 'model_states'):
        for key in tables[name]:
            values = tables[name][key].dropna().tolist()
            if key in INDEX and any(not isinstance(v, numbers.Integral) or isinstance(v, (bool, np.bool_)) for v in values):
                raise ValueError('C112 exact index type changed: '+name+'.'+key)
            if key in BOOL and any(not isinstance(v, (bool, np.bool_)) for v in values):
                raise ValueError('C112 boolean flag type changed: '+name+'.'+key)
            if key in TEXT and any(not isinstance(v, str) for v in values):
                raise ValueError('C112 exact text identity changed: '+name+'.'+key)


def verify_view(root, provenance, manifest, view_name, view, actions):
    name = manifest["name"]
    candidate = name in CENTRES
    required = MONEY|TRACE if candidate else MONEY|{'source_calendar'}
    if not required.issubset(view['artifacts']):
        raise ValueError('C112 required saved source/action/money schema missing')
    tables = {k: verify_table(root, v) for k, v in view['artifacts'].items()}
    verify_money(tables, view['metrics'], manifest['strategy'], provenance['target_csv']['values'])
    verify_input_proof(tables['positions'], view['metadata']['input_arrays'],
                       rates=tables['rate'], calendar=tables['source_calendar'])
    if actions is not None:
        verify_rate_view(root, view, BASE_VERSION if view_name.startswith('original_') else VIEW, provenance, actions)
    if candidate:
        op = specification(name)
        meta = view['metadata']
        if any(meta.get(k) != op[k] for k in ('policy_id', 'mode', 'variant')):
            raise ValueError('C112 centre identity or variant mismatch')
        if meta.get('policy_years') != list(R_YEARS):
            raise ValueError('C112 requires complete policy years')
        typed(tables)
        if view['metadata']['source_digest'] != provenance['candidate_raw_digest']:
            raise ValueError('C112 source digest differs from pre-callback provenance')
        raw = verify_source(tables, view['metadata'], manifest['strategy'])
        verify_trace(tables, view['metadata'], raw, name)


def verify_selected(out, require_real=False):
    root = Path(out)
    checked = verify(root)
    if checked['status'] != 'PASS' or checked['failed_attempts'] or checked['attempts'] != 8:
        raise ValueError('C112 requires exactly8 successful immutable attempts')
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    if provenance.get('round') != 'C112':
        raise ValueError('Wrong C112 selected provenance namespace')
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    actions = source_proof(root, provenance, events, require_real)
    successful = [x for x in events if x['status'] == 'SUCCESS']
    if [x['name'] for x in successful] != [*CONTROL_IDS, *CENTRES]:
        raise ValueError('C112 fixed8 scientific callback order/IDs differ')
    starts = {event['attempt_id']: event for event in events if event['status'] == 'START'}
    if provenance.get('role') not in ('author', 'independent'):
        raise ValueError('Missing C112 role')
    manifests, count = [], 0
    for event in successful:
        manifest = json.loads(within(root, event['manifest']).read_text())
        start = starts[event['attempt_id']]
        stored = json.loads(within(root, str(Path(event['manifest']).parent/'START.json')).read_text())
        if canonical(start) != canonical(stored) or any(
                start[k] != event[k] or event[k] != manifest[k]
                for k in ('name', 'strategy', 'attempt_id', 'run_id', 'provenance_sha256')):
            raise ValueError('C112 START/SUCCESS/manifest identity mismatch')
        manifests.append(manifest)
        name, views = manifest['name'], manifest['views']
        component = path_component(name)
        if manifest.get('path_component') != component or Path(event['manifest']).parts[0] != component+'_'+event['attempt_id']:
            raise ValueError('C112 scientific-ID/path encoding mismatch')
        candidate = name in CENTRES
        if manifest['strategy'] != (name[5:7] if candidate else name[-2:]):
            raise ValueError('C112 strategy mismatch')
        if set(views) != ({'primary'} if candidate else set(VIEWS)):
            raise ValueError('C112 fixed14 view inventory differs')
        for view_name, view in views.items():
            verify_view(root, provenance, manifest, view_name, view, actions)
            count += 1
    if count != 14:
        raise ValueError('C112 incomplete money-view inventory')
    verify_summary(json.loads((root/'result.json').read_text()), manifests)
    return dict(checked, production_views=count, source_calls=0, strategy_calls=0,
                fit_calls=0, teacher_calls=0, external_market_calls=0,
                scope='saved source/scalar witnesses/recorded ledger/canonical financial audits only')


def verify_artifacts(out):
    root = Path(out)
    result = json.loads((root/'result.json').read_text())
    if result.get('selected') == 'selected':
        boot = verify(root)
        selected = verify_selected(root/'selected', require_real=True)
        if boot['run_id'] != selected['run_id'] or result.get('run_id') != boot['run_id']:
            raise ValueError('BOOT/selected C112 run identity mismatch')
        return dict(boot=boot, selected=selected)
    return verify_selected(root)
