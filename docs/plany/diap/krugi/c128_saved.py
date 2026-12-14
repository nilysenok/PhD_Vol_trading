"""C128 immutable saved-only source/witness/money audit; no strategy callbacks."""
import json
from pathlib import Path
import numpy as np
from c104_artifacts import verify, within, verify_table, canonical, file_sha
from c105_savedrates import archived_actions, verify_rate_view
from c105_rates import VIEW, BASE_VERSION
from c106_spec import GOALS
from c109_inputs import verify_input_proof
from c110_saved_money import verify_money
from c114_saved_policy import verify_source
from c128_provenance import ROOT, fingerprint
from c128_spec import ALL_IDS, strategy_for, views_for, CENTRES, CONTROL_IDS, VIEWS, R_YEARS
from c128_stage import MONEY, TRACE
from c128_store import path_component
from c128_summary import verify_summary
from c128_saved_policy import verify_policy


def source_proof(root, provenance, events, require_real):
    actual = require_real or 'authorization' in provenance
    if not actual:
        if provenance.get('synthetic') is not True:
            raise ValueError('C128 injected fixtures must explicitly declare synthetic inputs')
        return None
    expected = fingerprint(provenance['control_descriptors'])
    if provenance.get('round') != 'C128' or provenance.get('policy_years') != list(R_YEARS):
        raise ValueError('C128 actual round/policy years missing')
    if provenance['target_csv']['values'] != GOALS:
        raise ValueError('C128 actual primary goals changed')
    inventories = [x['artifacts'] for x in events if x['status'] == 'SOURCE_SNAPSHOTS']
    if len(inventories) != 1:
        raise ValueError('C128 requires one complete source inventory')
    values = dict(provenance['code_sha256'], **provenance['contract_sha256'])
    inventory = inventories[0]
    if set(inventory) != set(values)|{'synthetic_proof'}:
        raise ValueError('C128 archived source/facts/proof inventory incomplete')
    for key in ('code_sha256', 'contract_sha256', 'environment'):
        if provenance.get(key) != expected[key]:
            raise ValueError('C128 executed/current qualified closure/environment differs')
    if any(inventory[p]['sha256'] != sha or file_sha(ROOT/p) != sha for p, sha in values.items()):
        raise ValueError('C128 archive/live source/fact bytes differ')
    auth = json.loads(within(root, inventory['synthetic_proof']['path']).read_text())
    if canonical(auth) != canonical(provenance.get('authorization')):
        raise ValueError('C128 archive GO/proof differs from executed authorization')
    proof = auth['synthetic']
    if proof.get('status') != 'PASS' or proof.get('check', {}).get('returncode') != 0:
        raise ValueError('C128 archived generated proof did not pass')
    for key, value in expected.items():
        if proof.get(key) != value:
            raise ValueError('C128 archived proof no longer binds qualified source/facts')
    return archived_actions(root, provenance, inventory)


def verify_view(root, provenance, manifest, view_name, view, actions, prior):
    name = manifest["name"]
    candidate = name not in CONTROL_IDS
    required = MONEY|TRACE if candidate else MONEY|{'source_calendar'}
    if name not in CONTROL_IDS:
        required = required|{'crossings'}
    elif 'crossings' in view['artifacts']:
        raise ValueError('Unexpected crossings')
    if not required.issubset(view['artifacts']):
        raise ValueError('C128 required saved source/action/money schema missing')
    tables = {k: verify_table(root, v) for k, v in view['artifacts'].items()}
    verify_money(tables, view['metrics'], manifest['strategy'], provenance['target_csv']['values'])
    verify_input_proof(tables['positions'], view['metadata']['input_arrays'],
                       rates=tables['rate'], calendar=tables['source_calendar'])
    if actions is not None:
        verify_rate_view(root, view, BASE_VERSION if view_name.startswith('original_') else VIEW, provenance, actions)
    if candidate:
        meta = view['metadata']
        if meta.get('policy_years') != list(R_YEARS):
            raise ValueError('C128 requires complete policy years')
        if view['metadata']['source_digest'] != provenance['candidate_raw_digest']:
            raise ValueError('C128 source digest differs from pre-callback provenance')
        raw = verify_source(tables, view['metadata'], manifest['strategy'])
        verify_policy(tables, view['metadata'], raw, name, view_name, prior)


def verify_selected(out, require_real=False):
    root = Path(out)
    checked = verify(root)
    if checked['status'] != 'PASS' or checked['failed_attempts'] or checked['attempts'] != 12:
        raise ValueError('C128 requires exactly12 successful immutable attempts')
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    if provenance.get('round') != 'C128':
        raise ValueError('Wrong C128 selected provenance namespace')
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    actions = source_proof(root, provenance, events, require_real)
    endpoints = [x['status'] for x in events if x['status'] in ('START','SUCCESS','ERROR')]
    if endpoints!=['START','SUCCESS']*len(ALL_IDS):
        raise ValueError('C128 callback lifecycle mismatch')
    successful = [x for x in events if x['status'] == 'SUCCESS']
    if [x['name'] for x in successful] != list(ALL_IDS):
        raise ValueError('C128 fixed12 scientific callback order/IDs differ')
    starts = {event['attempt_id']: event for event in events if event['status'] == 'START'}
    if len(starts)!=len(ALL_IDS):
        raise ValueError('Duplicate C128 attempt')
    if provenance.get('role') not in ('author', 'independent'):
        raise ValueError('Missing C128 role')
    manifests, count = [], 0
    prior = {}
    for event in successful:
        manifest = json.loads(within(root, event['manifest']).read_text())
        start = starts[event['attempt_id']]
        stored = json.loads(within(root, str(Path(event['manifest']).parent/'START.json')).read_text())
        if canonical(start) != canonical(stored) or any(
                start[k] != event[k] or event[k] != manifest[k]
                for k in ('name', 'strategy', 'attempt_id', 'run_id', 'provenance_sha256')):
            raise ValueError('C128 START/SUCCESS/manifest identity mismatch')
        manifests.append(manifest)
        name, views = manifest['name'], manifest['views']
        component = path_component(name)
        if manifest.get('path_component') != component or Path(event['manifest']).parts[0] != component+'_'+event['attempt_id']:
            raise ValueError('C128 scientific-ID/path encoding mismatch')
        candidate = name not in CONTROL_IDS
        if manifest['strategy'] != strategy_for(name):
            raise ValueError('C128 strategy mismatch')
        if set(views) != views_for(name):
            raise ValueError('C128 fixed18 view inventory differs')
        for view_name, view in views.items():
            verify_view(root, provenance, manifest, view_name, view, actions, prior)
            count += 1
    if count != 18:
        raise ValueError('C128 incomplete money-view inventory')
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
            raise ValueError('BOOT/selected C128 run identity mismatch')
        return dict(boot=boot, selected=selected)
    return verify_selected(root)
