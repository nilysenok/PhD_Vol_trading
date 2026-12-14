"""C112 guarded R entrypoint and separate saved-only audit; import has no ETL."""
import argparse
import json
from pathlib import Path
import signal
from c104_artifacts import RunStore, canonical
from c104_reproduce import archive_sources
from c110_stage import control_descriptors as operations
from c112_provenance import ROOT, proof_guard, provenance, fingerprint
from c112_spec import CENTRES, CONTROL_IDS, R_YEARS


def callbacks(full, standard, original, descriptors):
    from c112_book import SourceCache, central_result, control_result
    cache = SourceCache()
    result = {name: lambda n=name: central_result(full, n, years=R_YEARS, cache=cache) for name in CENTRES}
    for name in CONTROL_IDS:
        strategy = name[-2:]
        result[name] = lambda s=strategy: control_result(full, standard, original, descriptors[s])
    return result


def validate_frames(markets):
    import pandas as pd
    from c109_spec import GROUPS
    names = {t for group in GROUPS for t in group}
    for market in markets:
        if set(market['bary']) != names or len(market['dni']) == 0:
            raise ValueError('C112 actual R requires fixed17 nonempty financial frame')
        for raw in market['bary'].values():
            times = pd.to_datetime(raw.vremya)
            if not len(times) or (times < pd.Timestamp('2014-01-01')).any() or (times >= pd.Timestamp('2021-12-31')).any():
                raise ValueError('C112 R source must be bounded2014..2021-12-30')


def historical_body(boot, authorization, *, loader=None, role="author"):
    if loader is None:
        from c105_inputs import load_markets
        loader = load_markets
    full, standard, original, sources = loader()
    validate_frames((full, standard, original))
    descriptors = operations()
    if descriptors != authorization['synthetic']['control_descriptors']:
        raise ValueError('C112 control descriptors changed after synthetic proof')
    before = provenance(full, standard, original, sources, descriptors)
    before.update(authorization=authorization, run_id=boot.run_id)
    from c112_stage import run_stage
    from c112_registry import append_start
    def started(name, strategy, entry):
        append_start(ROOT/f'docs/plany/diap/cel/prosmotry_c112_{role}_{strategy}.csv', name, entry)
    def unchanged():
        latest = provenance(full, standard, original, sources, descriptors)
        latest.update(authorization=authorization, run_id=boot.run_id)
        if canonical(latest) != canonical(before):
            raise ValueError('C112 source/inputs/units/rates/goals/environment changed during RUN')
    build, score = callbacks, None
    if role == 'independent':
        from c112_independent import callbacks as build, score_result as score
    result = run_stage(boot.root/'selected', build(full, standard, original, descriptors), before,
        role=role, scorer=score,
        on_start=started, archive=lambda store: archive_sources(store, before, authorization),
        finish_check=unchanged)
    boot.finish(dict(selected='selected', run_id=boot.run_id))
    return result


def run(out, parent_go, synthetic_proof, *, loader=None, role="author"):
    if role not in ('author', 'independent'):
        raise ValueError('Unknown C112 role')
    if not isinstance(parent_go, str) or not parent_go.startswith('ROOT_GO_C112_'):
        raise PermissionError('Separate explicit C112 ROOT GO required before any data')
    authorization = dict(proof_guard(synthetic_proof), parent_go=parent_go)
    if Path(out).exists():
        raise FileExistsError('Refuse replacing C112 out')
    boot = RunStore(out, dict(round='C112', phase='BOOT', role=role, authorization=authorization))
    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('SIGTERM')))
    try:
        return historical_body(boot, authorization, loader=loader, role=role)
    except BaseException as error:
        boot.log('RUN_INTERRUPTED' if isinstance(error, (KeyboardInterrupt, SystemExit)) else 'RUN_ERROR',
                 name='run', exception=type(error).__name__, message=str(error))
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)


def verify_artifacts(out):
    from c112_saved import verify_artifacts as implementation
    return implementation(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    start = commands.add_parser('run')
    start.add_argument('--role', choices=['author', 'independent'], required=True)
    for flag in ('out', 'parent-go', 'synthetic-proof'):
        start.add_argument('--'+flag, required=True)
    commands.add_parser('verify').add_argument('--out', required=True)
    compare = commands.add_parser('compare')
    compare.add_argument('--author', required=True)
    compare.add_argument('--independent', required=True)
    args = parser.parse_args()
    if args.command == 'run':
        result = run(args.out, args.parent_go, args.synthetic_proof, role=args.role)
    elif args.command == 'verify':
        result = verify_artifacts(args.out)
    else:
        from c112_compare import compare_saved
        result = compare_saved(args.author, args.independent)
    print(canonical(result))


if __name__ == '__main__':
    main()
