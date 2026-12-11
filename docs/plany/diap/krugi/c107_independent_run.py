"""Independent production CLI. Historical reads require explicit root GO + proof."""
import argparse
import json
from pathlib import Path
import re
import sys
import pandas as pd
import c104_artifacts as artifacts

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent
FACTS = ('docs/plany/diap/kartochki/C107.md', 'docs/plany/diap/celi_chestnyj.csv',
         'docs/plany/diap/krugi/c103_unit_actions.json',
         'docs/plany/diap/kartochki/C105_RATE_VIEW.md',
         'docs/plany/diap/krugi/c105_rate_actions.json',
         'docs/plany/diap/krugi/key_rate_2014_2017_primary.csv',
         'docs/plany/diap/zadaniya/C107_IMPLEMENTATION_20261211.md')


def _bindings(proof_path, go):
    if not re.fullmatch(r'ROOT_GO_C107_[A-Za-z0-9]+', str(go)):
        raise ValueError('explicit ROOT_GO_C107_<implementationCommit> required')
    proof = json.loads(Path(proof_path).read_text())
    if proof.get('status') != 'PASS' or not proof.get('code_sha256') or not proof.get('contract_sha256'):
        raise ValueError('complete independent synthetic source proof required')
    from c107_independent_proof import environment
    if proof.get('environment') != environment():
        raise ValueError('numerical environment differs from synthetic proof')
    card = ROOT/'docs/plany/diap/kartochki/C107.md'
    if proof.get('card_sha256') != artifacts.file_sha(card):
        raise ValueError('synthetic proof/card mismatch')
    if not set(FACTS).issubset(proof['contract_sha256']):
        raise ValueError('synthetic proof omits unit/rate/target/governing facts')
    for mapping in ('code_sha256', 'contract_sha256'):
        for relative, expected in proof[mapping].items():
            path = artifacts.within(ROOT, relative)
            if artifacts.file_sha(path) != expected:
                raise ValueError('synthetic proof/current source mismatch: '+relative)
    from c104_provenance import source_closure
    closure = source_closure([Path(__file__), BASE/'c107_reproduce.py',
                              ROOT/'tests/diap/test_c107_research.py'])
    if not {str(path.relative_to(ROOT)) for path in closure}.issubset(proof['code_sha256']):
        raise ValueError('synthetic proof omits independent used source closure')
    if 'tests/diap/test_c107_research.py' not in proof['code_sha256']:
        raise ValueError('synthetic proof omits independent contract tests')
    from c104_provenance import target_snapshot
    from c107_independent_metrics import TARGETS
    targets = target_snapshot(ROOT/'docs/plany/diap/celi_chestnyj.csv')['values']
    keys = ('sharpe_ew', 'dohodnost_pct', 'prosadka_pct', 'dolya_pribylnyh_dnej_pct')
    if any([targets[s][k] for k in keys] != TARGETS[s] for s in TARGETS):
        raise ValueError('unchanged contract target values differ from independent reducer')
    return proof


def _archive(store, proof, sources):
    folder = store.root/'source_archive'
    folder.mkdir()
    records = {}
    for relative in sorted(set(proof['code_sha256']) | set(proof['contract_sha256'])):
        path = artifacts.within(ROOT, relative)
        expected = proof['code_sha256'].get(relative, proof['contract_sha256'].get(relative))
        if artifacts.file_sha(path) != expected:
            raise ValueError('source changed before immutable archive')
        target = folder/('code_'+str(len(records))+path.suffix)
        with target.open('xb') as stream:
            stream.write(path.read_bytes())
            stream.flush()
            import os
            os.fsync(stream.fileno())
        records[relative] = dict(path=str(target.relative_to(store.root)), sha256=artifacts.file_sha(target))
    for key, value in sources.items():
        target = folder/('input_'+artifacts.safe_component(key))
        if isinstance(value, pd.Series):
            value = value.rename('value').rename_axis('date').reset_index()
        if isinstance(value, pd.DataFrame):
            records[key] = artifacts.save_table(value, target.with_suffix('.parquet'), store.root)
        else:
            if isinstance(value, pd.DatetimeIndex):
                value = list(value)
            artifacts.durable_json(target.with_suffix('.json'), value)
            records[key] = dict(path=str(target.with_suffix('.json').relative_to(store.root)),
                                sha256=artifacts.file_sha(target.with_suffix('.json')))
    store.log('SOURCE_ARCHIVE', name='source', artifacts=records)


def _controls(full, standard, original, operation):
    import numpy as np
    from c104_book import control_result
    result = control_result(full, standard, original, operation)
    for view in result['views'].values():
        raw = view['tables']['positions']
        calendar = pd.DatetimeIndex(sorted(pd.to_datetime(raw['vremya']).dt.normalize().unique()))
        gaps = np.ones(len(calendar))
        gaps[1:] = np.diff(calendar.values).astype('timedelta64[D]').astype(float)
        view['tables']['source_calendar'] = pd.DataFrame(dict(date=calendar, cal=gaps,
            annual_rate=view['market']['stavka'].reindex(calendar).to_numpy(float)))
    return result


def production_run(out, parent_go, synthetic_proof):
    proof = _bindings(synthetic_proof, parent_go)
    boot = artifacts.RunStore(out, dict(role='independent', contract='C107', parent_go=parent_go,
                                       synthetic_proof=proof, proof_sha256=artifacts.file_sha(synthetic_proof)))
    try:
        boot.log('ETL_START', name='bounded_selected_inputs')
        from c105_inputs import load_markets
        from c104_provenance import provenance
        from c100_reproduce import controls
        from c107_independent_pipeline import central_result, R_YEARS
        from c107_independent_stage import run_stage, NAMES
        full, standard, original, sources = load_markets()
        if len(full['bary']) != 17 or any(raw['vremya'].max() >= pd.Timestamp('2021-12-31')
                                        for raw in full['bary'].values()):
            raise ValueError('independent R production requires bounded17-stock <=2021-12-30')
        operations = controls()
        baseline = provenance(full, standard, original, sources, operations, seeds=[Path(__file__)])
        facts = dict(baseline)
        facts.update(round='C107', role='independent', code_sha256=proof['code_sha256'],
                     contract_sha256=proof['contract_sha256'], card_sha256=proof['card_sha256'],
                     policy_years=list(R_YEARS), source_scope_end='2021-12-30')
        from c104_provenance import selected_digest
        if sources['rate_view_proof']['view_id'] != 'C105_CBR_EFFECTIVE_2014_V1':
            raise ValueError('accepted corrected rate-view evidence required')
        facts['rate_view'] = dict(sources['rate_view_proof'], selected_hashes={key: selected_digest(sources[key])
            for key in ('rate_base_nominal', 'rate_adjusted_nominal', 'rate_base_calendar', 'rate_adjusted_calendar')})
        callbacks = {name: lambda n=name: central_result(full, n, years=R_YEARS) for name in NAMES}
        callbacks.update({f'control_{s}': lambda s=s: _controls(full, standard, original, operations[s])
                          for s in ('S5', 'S6')})
        selected = Path(out)/'selected'
        def finish_check():
            if provenance(full, standard, original, sources, operations, seeds=[Path(__file__)]) != baseline:
                raise ValueError('selected inputs/source changed during independent RUN')
            _bindings(synthetic_proof, parent_go)
        from c107_registry import append_start
        def on_start(name, strategy, entry):
            parameter = 'fixed size1' if name.startswith('control') else .65 if name.endswith('-2') else 3
            append_start(ROOT/f'docs/plany/diap/cel/prosmotry_c107_independent_{strategy}.csv',
                         name, parameter, entry)
        result = run_stage(selected, callbacks, facts, archive=lambda store: _archive(store, proof, sources),
                           finish_check=finish_check, on_start=on_start)
        deferred = dict(status='DEFERRED', reason='saved author comparison not yet requested')
        boot.finish(dict(role='independent', selected='selected', result=result, comparison=deferred))
        return dict(result, comparison=deferred)
    except BaseException as error:
        boot.log('RUN_ERROR', name='boot', exception=type(error).__name__, message=str(error))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run')
    run.add_argument('--out', required=True)
    run.add_argument('--parent-go', required=True)
    run.add_argument('--synthetic-proof', required=True)
    verify = commands.add_parser('verify')
    verify.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.command == 'run':
        result = production_run(args.out, args.parent_go, args.synthetic_proof)
    else:
        from c107_independent_stage import verify as saved_verify
        root = Path(args.out)
        if (root/'selected').is_dir():
            artifacts.verify(root)
        result = saved_verify(root/'selected' if (root/'selected').is_dir() else root)
    print(json.dumps(result, default=artifacts.serial, sort_keys=True))


if __name__ == '__main__':
    main()
