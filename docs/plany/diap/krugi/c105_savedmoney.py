"""C105 artifact-only production trace/source inventory on generic money replay."""
import json
import hashlib
import numpy as np
import pandas as pd
from c104_artifacts import within, canonical
from c104_reproduce import verify_production
from c105_spec import GOALS

TRACE = {'events', 'states', 'peers', 'fits', 'selected_labels', 'paper_labels',
         'paper_transitions', 'paper_nodes', 'ledger', 'campaigns', 'decisions',
         'stops', 'exit_peers'}


def verify_sources(root):
    record = json.loads((root/'provenance.json').read_text())['provenance']
    if (record.get('round') != 'C105' or record.get('preregistered_goal_values') != GOALS
            or record.get('target_csv', {}).get('values') != GOALS):
        raise ValueError('C105 exact preregistered goal proof missing')
    logs = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    snapshots = [x for x in logs if x['status'] == 'SOURCE_SNAPSHOTS']
    if len(snapshots) != 1:
        raise ValueError('Exactly one source snapshot inventory required')
    actual = snapshots[0]['artifacts']
    expected = dict(record['code_sha256'], **record['contract_sha256'])
    if set(actual) != set(expected)|{'synthetic_proof'}:
        raise ValueError('Snapshot source/contract inventory incomplete')
    if not any(path.endswith('/C105.md') for path in expected):
        raise ValueError('C105 preregistration snapshot missing')
    for path, digest in expected.items():
        if actual[path]['sha256'] != digest:
            raise ValueError('Archived source differs from selected provenance')
    auth = json.loads(within(root, actual['synthetic_proof']['path']).read_text())
    if canonical(auth) != canonical(record['authorization']):
        raise ValueError('Archived independent proof differs from authorization')


def trace_tables(root, manifest):
    view = manifest['views']['primary']
    artifacts = view['artifacts']
    if not TRACE.issubset(artifacts):
        raise ValueError('C105 required actual/paper/fit/peer evidence missing')
    tables = {key: pd.read_parquet(within(root, artifacts[key]['path']))
              for key in ('positions', 'states', 'fits', 'selected_labels', 'paper_labels')}
    if len(tables['positions']) != len(tables['states']):
        raise ValueError('One decision-state row per actual raw bar required')
    p = tables['positions'].sort_values(['ticker', 'bar']).reset_index(drop=True)
    s = tables['states'].sort_values(['ticker', 'bar']).reset_index(drop=True)
    if not p[['ticker', 'bar']].equals(s[['ticker', 'bar']]):
        raise ValueError('Per-ticker raw state/bar coverage differs from actual arrays')
    if not (pd.to_datetime(p.vremya).reset_index(drop=True)+pd.Timedelta(minutes=10)
            == pd.to_datetime(s.timestamp).reset_index(drop=True)).all():
        raise ValueError('Persisted states must be closed-bar decisions')
    fits = tables['fits']
    if not fits.empty:
        if not np.isfinite(fits.loc[fits.valid, ['Q', 'V', 'n']].to_numpy(float)).all():
            raise ValueError('Nonfinite persisted valid Bellman table')
        unsupported = fits.n < 5
        if not (fits.loc[unsupported, ['Q', 'V']] == 0).all().all():
            raise ValueError('Unsupported Bellman cells must have Q=V=0')
    selected = tables['selected_labels']
    if not selected.empty and not (pd.to_datetime(selected.label_end) < pd.to_datetime(selected.fit_time)).all():
        raise ValueError('Persisted Bellman selection violates strict purge')
    labels = tables['paper_labels']
    if not labels.empty and not (labels.namespace == 'counterfactual_gross_price').all():
        raise ValueError('Paper labels lost separate counterfactual namespace')


def verify_input_arrays(root, view):
    inventory = view.get('metadata', {}).get('input_bar_inventory', {})
    if len(inventory) != 17:
        raise ValueError('Production requires input full-array inventory for17 tickers')
    positions = pd.read_parquet(within(root, view['artifacts']['positions']['path']))
    if set(positions.ticker) != set(inventory):
        raise ValueError('Full-array ticker inventory mismatch')
    for ticker, expected in inventory.items():
        frame = positions[positions.ticker == ticker]
        digest = hashlib.sha256(pd.DatetimeIndex(frame.vremya).asi8.astype('<i8').tobytes()).hexdigest()
        if (len(frame) != expected['rows'] or digest != expected['time_sha256']
                or not np.array_equal(frame.bar.to_numpy(), np.arange(len(frame)))):
            raise ValueError('Full input timestamp/bar arrays are incomplete')


def verify_production_c105(root, checked):
    from c105_savedrates import archived_actions, verify_rate_view
    from c105_rates import VIEW, BASE_VERSION
    verify_production(root, checked)
    verify_sources(root)
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    snapshot = next(x['artifacts'] for x in events if x['status'] == 'SOURCE_SNAPSHOTS')
    actions = archived_actions(root, provenance, snapshot)
    for event in events:
        if event['status'] == 'SUCCESS':
            manifest = json.loads(within(root, event['manifest']).read_text())
            for name, view in manifest['views'].items():
                verify_input_arrays(root, view)
                rate_view = BASE_VERSION if name in ('original_unmasked_standard', 'original_cut_standard') else VIEW
                verify_rate_view(root, view, rate_view, provenance, actions)
            if not event['name'].startswith('control_'):
                trace_tables(root, manifest)
