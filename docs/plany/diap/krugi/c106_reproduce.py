"""C106 gated RUN and genuinely saved-only verification; import performs no I/O."""
import argparse
import json
import signal
from pathlib import Path
from c104_artifacts import RunStore, file_sha, verify
from c104_reproduce import archive_sources, operations
from c106_spec import NAMES, CENTRES

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def proof_guard(parent_go, proof_path):
    from c106_provenance import source_closure, contracts
    if str(parent_go).strip() != 'C106_ROOT_GO':
        raise PermissionError('Separate exact C106_ROOT_GO required')
    path = Path(proof_path)
    proof = json.loads(path.read_text())
    if proof.get('status') != 'PASS':
        raise PermissionError('Independent current C106 synthetic PASS required')
    hashes = proof.get('code_sha256', {})
    if not hashes:
        raise PermissionError('Synthetic proof misses code SHA')
    expected = {p.resolve() for p in source_closure([Path(__file__), BASE/'c106_spec.py'])}
    supplied = set()
    for name, digest in hashes.items():
        source = Path(name) if Path(name).is_absolute() else ROOT/name
        if not source.is_file() and len(Path(name).parts) == 1:
            source = BASE/name
        if file_sha(source) != digest:
            raise PermissionError('Source changed after synthetic proof')
        supplied.add(source.resolve())
    card = ROOT/'docs/plany/diap/kartochki/C106.md'
    if not expected.issubset(supplied) or proof.get('card_sha256') != file_sha(card):
        raise PermissionError('Proof misses current C106 closure/card')
    facts = proof.get('contract_sha256', {})
    for source in contracts():
        if facts.get(str(source.relative_to(ROOT))) != file_sha(source):
            raise PermissionError('Proof misses current C106 unit/rate/goal facts')
    return dict(parent_go=parent_go, synthetic_proof=str(path),
                synthetic_proof_sha256=file_sha(path), synthetic=proof)


def evaluate(store, full, standard, original, ops, registry):
    from c106_book import SourceCache, central_result, control_result, score_result
    from c106_registry import append_start
    from c100_reproduce import primary
    controls, centres, cache = {}, {}, SourceCache()
    for strategy in ('S5', 'S6'):
        name = 'control_'+strategy
        hook = lambda entry, n=name, s=strategy: append_start(
            registry/f'prosmotry_c106_{s}.csv', n, 'fixed size1', entry)
        controls[strategy] = store.evaluate(name, strategy,
            lambda s=strategy: control_result(full, standard, original, ops[s]),
            scorer=lambda result, s=strategy: score_result(result, s), on_start=hook)
    for name in NAMES:
        strategy = name[:2]
        hook = lambda entry, n=name, s=strategy: append_start(
            registry/f'prosmotry_c106_{s}.csv', n, CENTRES[n], entry)
        manifest = store.evaluate(name, strategy, lambda n=name: central_result(full, n, cache),
            scorer=lambda result, s=strategy: score_result(result, s), on_start=hook)
        metrics = manifest['views']['primary']['metrics']
        baseline = controls[strategy]['views']['normalized_cut_fullraw']['metrics']
        centres[name] = dict(attempt_id=manifest['attempt_id'], metrics=metrics,
                            primary_screen=primary(metrics, baseline, strategy))
    return dict(controls=controls, centres=centres, names=NAMES,
        primary_control_view='normalized_cut_fullraw', history_window=['2015-01-01', '2021-12-30'])


def historical_body(boot, authorization):
    import pandas as pd
    from c105_inputs import load_markets
    from c106_provenance import provenance
    full, standard, original, sources = load_markets()
    if len(full['bumagi']) != 17 or any(b.vremya.max() >= pd.Timestamp('2021-12-31')
                                      for b in full['bary'].values()):
        raise ValueError('Development-only17-ticker loader contract violated')
    ops = operations()
    inputs = provenance(full, standard, original, sources, ops)
    inputs['authorization'] = authorization
    store = RunStore(boot.root/'selected', inputs, run_id=boot.run_id)
    archive_sources(store, inputs, authorization)
    result = evaluate(store, full, standard, original, ops, ROOT/'docs/plany/diap/cel')
    latest = provenance(full, standard, original, sources, ops)
    latest['authorization'] = authorization
    if latest != inputs:
        raise ValueError('Selected inputs/code/goals changed during C106 RUN')
    store.finish(result)
    boot.finish(dict(selected='selected', run_id=store.run_id))
    return result


def run(path, parent_go, synthetic_proof):
    authorization = proof_guard(parent_go, synthetic_proof)
    if Path(path).exists():
        raise FileExistsError('Refuse replacing C106 output')
    boot = RunStore(path, dict(phase='BOOT', authorization=authorization, round='C106'))
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    try:
        return historical_body(boot, authorization)
    except BaseException as error:
        boot.log('RUN_INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit))
                 else 'RUN_ERROR', name='run', exception=type(error).__name__, message=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def verify_artifacts(path):
    from c106_saved import verify_production_c106
    root = Path(path)
    boot = verify(root)
    result = json.loads((root/'result.json').read_text())
    if result.get('selected') == 'selected':
        selected = verify(root/'selected')
        verify_production_c106(root/'selected', selected)
        return dict(boot=boot, selected=selected, historical_reruns=0)
    verify_production_c106(root, boot)
    return boot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify', help='saved artifact verification only')
    check.add_argument('--out', required=True)
    execute = commands.add_parser('run', help='independent synthetic plus separate root GO required')
    execute.add_argument('--out', required=True)
    execute.add_argument('--parent-go', required=True)
    execute.add_argument('--synthetic-proof', required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        print(json.dumps(verify_artifacts(args.out), sort_keys=True))
    else:
        run(args.out, args.parent_go, args.synthetic_proof)


if __name__ == '__main__':
    main()
