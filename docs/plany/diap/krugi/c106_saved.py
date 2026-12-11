"""Saved-only C106 inventory/trace/rate checks over unchanged monetary replay."""
import json
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical
from c104_reproduce import verify_production
from c105_savedmoney import verify_input_arrays
from c106_spec import GOALS


def verify_sources(root):
    record = json.loads((root/'provenance.json').read_text())['provenance']
    if (record.get('round') != 'C106' or record.get('preregistered_goal_values') != GOALS
            or record.get('target_csv', {}).get('values') != GOALS):
        raise ValueError('C106 round/goal proof missing')
    logs = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    snapshots = [x for x in logs if x['status'] == 'SOURCE_SNAPSHOTS']
    if len(snapshots) != 1:
        raise ValueError('Exactly one source snapshot inventory required')
    actual = snapshots[0]['artifacts']
    expected = dict(record['code_sha256'], **record['contract_sha256'])
    if set(actual) != set(expected)|{'synthetic_proof'}:
        raise ValueError('Snapshot source/contract inventory incomplete')
    if not any(path.endswith('/C106.md') for path in expected):
        raise ValueError('C106 preregistration snapshot missing')
    if any(actual[path]['sha256'] != digest for path, digest in expected.items()):
        raise ValueError('Archived selected source differs')
    auth = json.loads(within(root, actual['synthetic_proof']['path']).read_text())
    if canonical(auth) != canonical(record['authorization']):
        raise ValueError('Archived independent proof differs from authorization')
    return record, logs, actual


def verify_trace(root, manifest):
    from c106_saved_trace import source_evidence, mixture_evidence
    artifacts = manifest['views']['primary']['artifacts']
    common = {'events', 'ledger', 'campaigns', 'decisions', 'trace_positions'}
    specific = ({'masks', 'netting', 'participation', 'alpha', 'global_alpha',
                 'expert1_directives', 'expert2_directives', 'expert1_campaigns', 'expert2_campaigns'}
        if manifest['name'].endswith('3') else
        {'shadow_positions', 'shadow_ledger', 'shadow_campaigns', 'shadow_directives', 'directives'})
    if not (common|specific).issubset(artifacts):
        raise ValueError('C106 complete actual/shadow/mixture trace missing')
    positions = pd.read_parquet(within(root, artifacts['positions']['path']))
    trace = pd.read_parquet(within(root, artifacts['trace_positions']['path']))
    p = positions.sort_values(['ticker', 'bar']).reset_index(drop=True)
    t = trace.sort_values(['ticker', 'bar']).reset_index(drop=True)
    if not p[['ticker', 'bar']].equals(t[['ticker', 'bar']]):
        raise ValueError('C106 full-array trace coverage mismatch')
    if not np.array_equal(p.position.to_numpy(), t.position.to_numpy()):
        raise ValueError('C106 monetary positions differ from saved actual trace')
    if manifest['name'].endswith('3'):
        mixture_evidence(root, artifacts, p)
    else:
        source_evidence(root, artifacts, p)


def verify_production_c106(root, checked):
    from c105_savedrates import archived_actions, verify_rate_view
    from c105_rates import VIEW, BASE_VERSION
    verify_production(root, checked)
    provenance, events, snapshots = verify_sources(root)
    actions = archived_actions(root, provenance, snapshots)
    for event in events:
        if event['status'] != 'SUCCESS':
            continue
        manifest = json.loads(within(root, event['manifest']).read_text())
        for name, view in manifest['views'].items():
            verify_input_arrays(root, view)
            expected = BASE_VERSION if name in ('original_unmasked_standard', 'original_cut_standard') else VIEW
            verify_rate_view(root, view, expected, provenance, actions)
        if not event['name'].startswith('control_'):
            verify_trace(root, manifest)
