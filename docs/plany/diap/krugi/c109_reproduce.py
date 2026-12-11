"""C109 guarded run / saved-only verify / saved-role compare. No import ETL."""
import argparse
import json
import signal
from pathlib import Path
from c104_artifacts import RunStore, file_sha, verify
from c104_reproduce import archive_sources, operations
from c109_spec import NAMES, CENTRES, R_YEARS, GROUPS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def proof_guard(parent_go, synthetic_proof):
    from c109_provenance import contracts, combined_sources, environment
    if not str(parent_go).startswith('ROOT_GO_C109_'):
        raise PermissionError('Separate explicit C109 root historical GO required')
    path = Path(synthetic_proof)
    proof = json.loads(path.read_text())
    if proof.get('status') != 'PASS' or proof.get('environment') != environment():
        raise PermissionError('Current combined synthetic PASS/exact environment required')
    supplied = set()
    for relative, expected in proof.get('code_sha256', {}).items():
        source = (ROOT/relative).resolve()
        if not source.is_relative_to(ROOT) or source.suffix != '.py' or file_sha(source) != expected:
            raise PermissionError('Source/test proof binding invalid or changed')
        supplied.add(source)
    if not set(combined_sources()).issubset(supplied):
        raise PermissionError('Combined author/independent/test source closure incomplete')
    for source in contracts():
        if proof.get('contract_sha256', {}).get(str(source.relative_to(ROOT))) != file_sha(source):
            raise PermissionError('Current C109 contract/fact proof missing or changed')
    if proof.get('card_sha256') != file_sha(ROOT/'docs/plany/diap/kartochki/C109.md'):
        raise PermissionError('C109 final preregistration SHA not bound')
    return dict(parent_go=str(parent_go), synthetic_proof=str(path),
                synthetic_proof_sha256=file_sha(path), synthetic=proof)


def callbacks(full, standard, original, ops):
    from c109_pipeline import central_result, control_result
    cache = {}
    result = {name: lambda n=name: central_result(full, n, years=R_YEARS, cache=cache) for name in NAMES}
    for strategy in ('S5', 'S6'):
        result['control_'+strategy] = lambda s=strategy: control_result(full, standard, original, ops[s])
    return result


def historical_body(boot, authorization):
    import pandas as pd
    from c105_inputs import load_markets
    from c109_provenance import provenance
    from c109_stage import run_stage
    from c109_registry import append_start
    full, standard, original, sources = load_markets()
    expected = {ticker for group in GROUPS for ticker in group}
    for market in (full, standard, original):
        if set(market['bary']) != expected or any(raw.vremya.max() >= pd.Timestamp('2021-12-31')
                                                for raw in market['bary'].values()):
            raise ValueError('C109 development-only fixed17 ETL boundary violated')
    ops = operations()
    inputs = provenance(full, standard, original, sources, ops)
    inputs.update(authorization=authorization, run_id=boot.run_id)
    registry = ROOT/'docs/plany/diap/cel'
    def started(name, strategy, entry):
        append_start(registry/f'prosmotry_c109_{strategy}.csv', name,
                     CENTRES.get(name, 'fixed size1'), entry)
    def unchanged():
        latest = provenance(full, standard, original, sources, ops)
        latest.update(authorization=authorization, run_id=boot.run_id)
        if latest != inputs:
            raise ValueError('C109 selected inputs/source/goals changed during frozen RUN')
    result = run_stage(boot.root/'selected', callbacks(full, standard, original, ops), inputs,
        on_start=started, archive=lambda store: archive_sources(store, inputs, authorization),
        finish_check=unchanged)
    boot.finish(dict(selected='selected', run_id=boot.run_id))
    return result


def run(out, parent_go, synthetic_proof):
    authorization = proof_guard(parent_go, synthetic_proof)
    if Path(out).exists():
        raise FileExistsError('Refuse replacing C109 output')
    boot = RunStore(out, dict(phase='BOOT', role='author', authorization=authorization, round='C109'))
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


def verify_artifacts(out):
    from c109_saved import verify_production
    root = Path(out)
    boot = verify(root)
    result = json.loads((root/'result.json').read_text())
    if result.get('selected') == 'selected':
        checked = verify(root/'selected')
        semantics = verify_production(root/'selected', checked, require_real=True)
        return dict(boot=boot, selected=checked, semantics=semantics, historical_reruns=0)
    semantics = verify_production(root, boot)
    return dict(integrity=boot, semantics=semantics, historical_reruns=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify', help='saved artifact integrity/definition audit only')
    check.add_argument('--out', required=True)
    execute = commands.add_parser('run', help='separate root GO and combined synthetic proof required')
    for flag in ('out', 'parent-go', 'synthetic-proof'):
        execute.add_argument('--'+flag, required=True)
    compare = commands.add_parser('compare', help='compare two immutable role outputs')
    compare.add_argument('--author', required=True)
    compare.add_argument('--independent', required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        print(json.dumps(verify_artifacts(args.out), sort_keys=True))
    elif args.command == 'compare':
        from c109_compare import compare_saved
        print(json.dumps(compare_saved(args.author, args.independent), sort_keys=True))
    else:
        run(args.out, args.parent_go, args.synthetic_proof)


if __name__ == '__main__':
    main()
