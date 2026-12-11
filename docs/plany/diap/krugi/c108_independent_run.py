"""Experimental C108 fake-only runner. Structural NO_GO forbids history."""
import argparse
import json
from pathlib import Path


def run(out,*,synthetic=False):
    if not synthetic:
        raise PermissionError('C108 structural NO_GO: no historical execution')
    if Path(out).exists():
        raise FileExistsError('Refuse replacing C108 output')
    from c108_independent_fixtures import callbacks
    from c108_independent_pipeline import central_result
    from c108_independent_saved import write_run
    return write_run(callbacks(central_result,positive=True),out,
        dict(synthetic=True,role='independent',round='C108',
             scope='experimental_synthetic_only',structural_admissibility='NO_GO'))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest='command',required=True)
    execute=commands.add_parser('run');execute.add_argument('--out',required=True)
    execute.add_argument('--synthetic',action='store_true')
    verify=commands.add_parser('verify');verify.add_argument('--out',required=True)
    compare=commands.add_parser('compare');compare.add_argument('--independent',required=True);compare.add_argument('--author')
    proof=commands.add_parser('proof');proof.add_argument('--out',required=True)
    args=parser.parse_args(argv)
    if args.command=='run':
        result=run(args.out,synthetic=args.synthetic)
    elif args.command=='verify':
        from c108_independent_saved import verify_run
        result=verify_run(args.out)
    elif args.command=='compare':
        from c108_independent_compare import compare as compare_saved
        result=compare_saved(args.independent,args.author)
    else:
        from c108_independent_proof import produce
        result=produce(args.out)
    print(json.dumps(result,sort_keys=True,default=str))


if __name__=='__main__':
    main()
