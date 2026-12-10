"""C104 gated runner. `verify --out PATH` is artifact-only, never a rerun.

Import has no history/model/financial-loader side effects. Historical run
requires a separate parent GO and a PASS synthetic proof for current code.
"""
import argparse
import json
import signal
from pathlib import Path

from c104_artifacts import RunStore, durable_json, file_sha, verify
from c104_spec import NAMES, CENTRES

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def operations():
    from copy import deepcopy
    from c100_reproduce import controls
    result = deepcopy(controls())
    for operation in result.values():
        operation['razmer'] = 1.
    return result


def proof_guard(parent_go, proof_path):
    from c104_provenance import source_closure
    if not parent_go or not str(parent_go).strip():
        raise PermissionError('Separate explicit parent historical GO required')
    path = Path(proof_path)
    proof = json.loads(path.read_text())
    if proof.get('status') != 'PASS':
        raise PermissionError('Independent synthetic PASS required')
    code = proof.get('code_sha256')
    if not isinstance(code, dict) or not code:
        raise PermissionError('Synthetic proof must bind current C104 code hashes')
    required = {p.resolve() for p in source_closure([Path(__file__), BASE/'c104_spec.py'])
                if p.name.startswith('c104_')}
    supplied = set()
    for name, expected in code.items():
        candidate = ROOT/name if not Path(name).is_absolute() else Path(name)
        if not candidate.is_file() and len(Path(name).parts) == 1:
            candidate = BASE/name
        supplied.add(candidate.resolve())
        if file_sha(candidate) != expected:
            raise PermissionError('Code changed since independent synthetic proof')
    if not required.issubset(supplied):
        raise PermissionError('Synthetic proof misses used C104 modules')
    return dict(parent_go=str(parent_go), synthetic_proof=str(path),
                synthetic_proof_sha256=file_sha(path), synthetic=proof)


def archive_sources(store, inputs, proof):
    folder = store.root/'sources'
    folder.mkdir(exist_ok=False)
    paths = dict(inputs['code_sha256'], **inputs['contract_sha256'])
    records = {}
    for index, (relative, expected) in enumerate(sorted(paths.items())):
        source = ROOT/relative
        if file_sha(source) != expected:
            raise ValueError('Source changed before immutable snapshot')
        destination = folder/(str(index)+'_'+source.name)
        with destination.open('xb') as stream:
            stream.write(source.read_bytes())
            stream.flush()
            import os
            os.fsync(stream.fileno())
        records[relative] = dict(path=str(destination.relative_to(store.root)), sha256=expected)
    destination = folder/'synthetic_proof.json'
    durable_json(destination, proof)
    records['synthetic_proof'] = dict(path=str(destination.relative_to(store.root)),
                                     sha256=file_sha(destination))
    store.log('SOURCE_SNAPSHOTS', name='run', artifacts=records)


def score(strategy):
    from c104_book import score_result
    return lambda result: score_result(result, strategy)


def evaluate_controls(store, full, standard, original, ops, registry):
    from c104_book import control_result
    from c104_registry import append_start
    result = {}
    for strategy in ('S5', 'S6'):
        name = 'control_'+strategy
        start = lambda entry, name=name, strategy=strategy: append_start(
            registry/f'prosmotry_c104_{strategy}.csv', name, 'fixed size1', entry)
        result[strategy] = store.evaluate(name, strategy,
            lambda strategy=strategy: control_result(full, standard, original, ops[strategy]),
            scorer=score(strategy), on_start=start)
    return result


def evaluate_centres(store, market, controls, registry):
    from c104_book import central_result
    from c104_registry import append_start
    from c100_reproduce import primary
    result = {}
    for name in NAMES:
        strategy = name[:2]
        start = lambda entry, name=name, strategy=strategy: append_start(
            registry/f'prosmotry_c104_{strategy}.csv', name, CENTRES[name], entry)
        manifest = store.evaluate(name, strategy, lambda name=name: central_result(market, name),
                                 scorer=score(strategy), on_start=start)
        metrics = manifest['views']['primary']['metrics']
        baseline = controls[strategy]['views']['normalized_cut_fullraw']['metrics']
        result[name] = dict(attempt_id=manifest['attempt_id'], metrics=metrics,
                            primary_screen=primary(metrics, baseline, strategy))
    return result


def run(path, parent_go, synthetic_proof):
    from c104_provenance import provenance
    authorization = proof_guard(parent_go, synthetic_proof)
    if Path(path).exists():
        raise FileExistsError('Refuse replacing C104 run output')
    # Boot lifecycle is durable before even a bounded history loader is called.
    boot = RunStore(path, dict(phase='BOOT', authorization=authorization))
    old_handler = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    try:
        return historical_body(boot, authorization)
    except BaseException as error:
        boot.log('RUN_INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit))
                 else 'RUN_ERROR', name='run', exception=type(error).__name__, message=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, old_handler)


def historical_body(boot, authorization):
    import pandas as pd
    from c103_inputs import load_markets
    from c104_provenance import provenance
    full, standard, original, sources = load_markets()
    if len(full['bumagi']) != 17:
        raise ValueError('C104 requires exactly17 tickers')
    if any(b.vremya.max() >= pd.Timestamp('2021-12-31') for b in full['bary'].values()):
        raise ValueError('Bounded-development loader contract violated')
    ops = operations()
    inputs = provenance(full, standard, original, sources, ops)
    inputs['authorization'] = authorization
    # BOOT and selected-input run are separate immutable artifact trees.
    store = RunStore(boot.root/'selected', inputs, run_id=boot.run_id)
    archive_sources(store, inputs, authorization)
    registry = ROOT/'docs/plany/diap/cel'
    controls = evaluate_controls(store, full, standard, original, ops, registry)
    centres = evaluate_centres(store, full, controls, registry)
    latest = provenance(full, standard, original, sources, ops)
    latest['authorization'] = authorization
    if latest != inputs:
        raise ValueError('Selected inputs/code/targets changed during C104 run')
    result = dict(controls=controls, centres=centres, names=NAMES,
                  primary_control_view='normalized_cut_fullraw', history_window=['2015-01-01', '2021-12-30'])
    store.finish(result)
    boot.finish(dict(selected='selected', run_id=store.run_id))
    return result


def verify_artifacts(path):
    """Boot wrapper resolves only an artifact subtree, never market inputs."""
    root = Path(path)
    first = verify(root)
    result = json.loads((root/'result.json').read_text())
    if result.get('selected') == 'selected':
        selected = verify(root/'selected')
        verify_production(root/'selected', selected)
        return dict(boot=first, selected=selected, historical_reruns=0)
    verify_production(root, first)
    return first


def verify_production(root, checked):
    """Fixed preregistered inventory; generic integrity alone cannot pass RUN."""
    from c104_artifacts import canonical, within
    from c104_saved_money import SIX, NEEDED
    views = {'original_unmasked_standard', 'original_cut_standard',
             'normalized_cut_standard', 'normalized_cut_fullraw'}
    expected = set(NAMES) | {'control_S5', 'control_S6'}
    events = [json.loads(x) for x in (root/'lifecycle.jsonl').read_text().splitlines()]
    successes = [x for x in events if x['status'] == 'SUCCESS']
    if len(successes) != 8 or {x['name'] for x in successes} != expected:
        raise ValueError('Production requires exactly six centres and two controls')
    if checked['attempts'] != 8 or checked['saved_money_views'] != 14:
        raise ValueError('Production requires eight complete attempts and fourteen monetary views')
    result = json.loads((root/'result.json').read_text())
    if (result.get('names') != list(NAMES) or set(result.get('centres', {})) != set(NAMES)
            or set(result.get('controls', {})) != {'S5', 'S6'}):
        raise ValueError('Production result inventory differs from preregistration')
    for event in successes:
        manifest = json.loads(within(root, event['manifest']).read_text())
        name = event['name']
        strategy = name[-2:] if name.startswith('control_') else name[:2]
        if manifest['name'] != name or manifest['strategy'] != strategy:
            raise ValueError('Production strategy/name mismatch')
        wanted = views if name.startswith('control_') else {'primary'}
        if set(manifest['views']) != wanted:
            raise ValueError('Production fixed view inventory mismatch')
        for view in manifest['views'].values():
            if not set(SIX).issubset(view['metrics']) or not NEEDED.issubset(view['artifacts']):
                raise ValueError('Production monetary evidence incomplete')
        if name.startswith('control_'):
            saved, actual = result['controls'][strategy], manifest
        else:
            saved = result['centres'][name]
            actual = dict(attempt_id=manifest['attempt_id'],
                          metrics=manifest['views']['primary']['metrics'])
            saved = {key: saved[key] for key in actual}
        if canonical(saved) != canonical(actual):
            raise ValueError('Production result does not match saved attempt')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify', help='artifact-only; no historical/model rerun')
    check.add_argument('--out', required=True)
    execute = commands.add_parser('run', help='requires independent synthetic and separate parent GO')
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
