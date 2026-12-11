"""Independent 8-callback/14-view lifecycle; shared immutable RunStore boundary."""
import json
from pathlib import Path
import c104_artifacts as artifacts
from c107_independent_metrics import primary

NAMES = ('S5-1', 'S5-2', 'S5-3', 'S6-1', 'S6-2', 'S6-3')
VIEWS = ('original_unmasked_standard', 'original_cut_standard',
         'normalized_cut_standard', 'normalized_cut_fullraw')
ORDER = ('control_S5', 'control_S6') + NAMES
REQUIRED = {'positions', 'events', 'trades', 'ledger', 'dni', 'rate',
            'best5_ranking', 'best5_selected', 'best5_reduced_days',
            'opportunities', 'paper_campaigns', 'paper_days', 'paper_ledger', 'source_calendar',
            'model_years', 'model_training', 'model_trees', 'model_predictions',
            'ranks', 'campaigns', 'decisions', 'states'}


def _wrapped(name, callback):
    def evaluate():
        value = callback()
        if set(value['views']) != (set(VIEWS) if name.startswith('control') else {'primary'}):
            raise ValueError('fixed registered views required')
        if not name.startswith('control'):
            if not REQUIRED.issubset(value['views']['primary']['tables']):
                raise ValueError('missing C107 semantic evidence tables')
        money = {'positions', 'events', 'trades', 'ledger', 'dni', 'rate',
                 'best5_ranking', 'best5_selected', 'best5_reduced_days'}
        if any(not money.issubset(view['tables']) for view in value['views'].values()):
            raise ValueError('missing complete monetary evidence')
        return value
    return evaluate


def run_stage(out, callbacks, provenance, role='independent', *, scorer=None, on_start=None, archive=None,
              finish_check=None):
    if set(callbacks) != set(ORDER):
        raise ValueError('exactly eight registered callbacks required')
    if role != 'independent':
        raise ValueError('independent runner role required')
    if scorer is None:
        from c107_independent_book import score_result
        scorer = score_result
    store = artifacts.RunStore(out, dict(provenance, role=role, contract='C107'))
    if archive:
        archive(store)
    result = dict(role=role, names=list(NAMES), controls={}, centres={},
                  primary_control_view=VIEWS[-1], history_window=['2015-01-01', '2021-12-30'])
    try:
        for name in ORDER:
            strategy = name[-2:] if name.startswith('control') else name[:2]
            start = None if on_start is None else lambda entry, n=name, s=strategy: on_start(n, s, entry)
            manifest = store.evaluate(name, strategy, _wrapped(name, callbacks[name]),
                scorer=lambda value, strategy=strategy: scorer(value, strategy), on_start=start)
            if name.startswith('control'):
                result['controls'][strategy] = manifest
            else:
                metrics = manifest['views']['primary']['metrics']
                control = result['controls'][strategy]['views'][VIEWS[-1]]['metrics']
                admission = primary(metrics, control, strategy)
                result['centres'][name] = dict(attempt_id=manifest['attempt_id'],
                                               metrics=metrics, primary_screen=admission)
        if finish_check is not None:
            finish_check()
        store.finish(result)
    except BaseException as error:
        store.log('RUN_ERROR', name='run', exception=type(error).__name__, message=str(error))
        raise
    return result


def verify(out, require_complete=True):
    base = artifacts.verify(out, require_complete=require_complete)
    if base['status'] != 'PASS':
        return base
    root = Path(out)
    qualification = _input_evidence(root)
    result = json.loads((root/'result.json').read_text())
    if result.get('role') not in ('author', 'independent') or set(result['names']) != set(NAMES):
        raise ValueError('C107 role or centre inventory mismatch')
    if set(result['centres']) != set(NAMES) or set(result['controls']) != {'S5', 'S6'}:
        raise ValueError('C107 missing centre/control result')
    events = [json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    success = [record for record in events if record['status'] == 'SUCCESS']
    if [r['name'] for r in success] != list(ORDER) or base['attempts'] != 8:
        raise ValueError('C107 callbacks/order/attempts mismatch')
    views = 0
    for record in success:
        manifest = json.loads((root/record['manifest']).read_text())
        name = record['name']
        expected = set(VIEWS) if name.startswith('control') else {'primary'}
        if set(manifest['views']) != expected:
            raise ValueError('C107 fixed view contract mismatch')
        views += len(expected)
        if name in NAMES:
            from c107_independent_saved import verify_candidate
            tables = {key: artifacts.verify_table(root, table)
                      for key, table in manifest['views']['primary']['artifacts'].items()}
            if not REQUIRED.issubset(tables):
                raise ValueError('C107 missing semantic tables')
            declared = manifest['views']['primary'].get('metadata', {}).get('policy_years')
            if declared != list(range(2015, 2022)):
                raise ValueError('R production requires declared fixed2015..2021 policy years')
            verify_candidate(tables, name, policy_years=declared, source_end='2021-12-30')
            metrics = manifest['views']['primary']['metrics']
            control = result['controls'][name[:2]]['views'][VIEWS[-1]]['metrics']
            if result['centres'][name]['primary_screen'] != primary(metrics, control, name[:2]):
                raise ValueError('C107 admission differs from saved metrics')
    if views != 14 or base['saved_money_views'] != 14:
        raise ValueError('C107 fourteen complete money views required')
    return dict(base, c107_semantics='PASS', role=result['role'], callbacks=8, views=14,
                input_evidence=qualification)


def _input_evidence(root):
    provenance = json.loads((root/'provenance.json').read_text())['provenance']
    if provenance.get('synthetic') is True:
        return 'synthetic_injected; no actual rate/input qualification'
    from c107_independent_run import FACTS
    contracts = provenance.get('contract_sha256', {})
    if not set(FACTS).issubset(contracts) or not provenance.get('selected_sources'):
        raise ValueError('actual selected input/code/fact evidence missing')
    rate = provenance.get('rate_view', {})
    if rate.get('view_id') != 'C105_CBR_EFFECTIVE_2014_V1' or rate.get('units') != 'annual_fraction':
        raise ValueError('actual corrected rate-view proof missing')
    if len(rate.get('selected_hashes', {})) != 4:
        raise ValueError('actual nominal/calendar base/adjusted evidence missing')
    events = [json.loads(line) for line in (root/'lifecycle.jsonl').read_text().splitlines()]
    snapshots = [event for event in events if event['status'] in ('SOURCE_ARCHIVE', 'SOURCE_SNAPSHOTS')]
    if len(snapshots) != 1:
        raise ValueError('immutable actual source snapshots missing')
    archived = snapshots[0]['artifacts']
    for relative, expected in dict(provenance['code_sha256'], **contracts).items():
        if archived.get(relative, {}).get('sha256') != expected:
            raise ValueError('archived source/fact differs from frozen proof')
    return 'bounded_selected actual input proof'
