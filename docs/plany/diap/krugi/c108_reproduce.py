"""C108 saved-only CLI; real history permanently denied by structural NO-GO."""
import argparse
import json
from pathlib import Path
from c104_artifacts import verify
from c108_spec import NAMES, R_YEARS

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def proof_guard(parent_go, synthetic_proof):
    raise PermissionError('C108 real history DENIED: structural NO_GO; synthetic PASS is not R permission')


def callbacks(full, standard, original, ops):
    from c108_pipeline import central_result, control_result
    result = {name: lambda n=name: central_result(full, n, years=R_YEARS) for name in NAMES}
    for strategy in ('S5', 'S6'):
        result['control_'+strategy] = lambda s=strategy: control_result(full, standard, original, ops[s])
    return result


def historical_body(boot, authorization):
    raise PermissionError('C108 historical body DENIED before ETL: structural NO_GO')


def run(out, parent_go, synthetic_proof):
    raise PermissionError('C108 real history DENIED before proof/OUT/ETL: structural NO_GO')


def verify_artifacts(out):
    from c108_saved import verify_production
    root = Path(out)
    boot = verify(root)
    result = json.loads((root/'result.json').read_text())
    if result.get('selected') == 'selected':
        selected = verify(root/'selected')
        semantics = verify_production(root/'selected', selected, require_real=True)
        return dict(boot=boot, selected=selected, semantics=semantics, historical_reruns=0)
    semantics = verify_production(root, boot)
    return dict(integrity=boot, semantics=semantics, historical_reruns=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    check = commands.add_parser('verify', help='saved artifact integrity/semantics only')
    check.add_argument('--out', required=True)
    compare = commands.add_parser('compare', help='saved-only author/independent monetary comparison')
    compare.add_argument('--author', required=True)
    compare.add_argument('--independent', required=True)
    execute = commands.add_parser('run', help='always DENIED: C108 structural NO_GO')
    execute.add_argument('--out', required=True)
    execute.add_argument('--parent-go', required=True)
    execute.add_argument('--synthetic-proof', required=True)
    args = parser.parse_args()
    if args.command == 'verify':
        print(json.dumps(verify_artifacts(args.out), sort_keys=True))
    elif args.command == 'compare':
        from c108_compare import compare_saved
        print(json.dumps(compare_saved(args.author, args.independent), sort_keys=True))
    else:
        run(args.out, args.parent_go, args.synthetic_proof)


if __name__ == '__main__':
    main()

