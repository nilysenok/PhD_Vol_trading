"""Purpose-guarded civil DEV replay; no top-level model/source imports."""
import argparse
from hashlib import sha256
from guard import DOC, ENDS, Stop, preflight, require, expected_keys


def run(check=False):
    permit = preflight()
    require(permit)
    from adapter import runtime, replay
    api = runtime(permit)
    from models_v2.gl3v.gibrid.screen591 import source
    from models_v2.gl3v.gibrid.own_lj_io import store, manifest
    data = DOC / 'data'
    if not check:
        data.mkdir(exist_ok=True)
        if list(data.iterdir()):
            raise Stop('STOP_REFUSE_OUTPUT_OVERWRITE')
    records, branches = [], []
    def emit(key, arrays):
        records.append(dict(key=key, **store(data / (key + '.npz'), arrays, check)))
        print(('CHECK ' if check else 'WRITE ') + key, flush=True)
    for tag, end, year in ENDS:
        log = data / (tag + '_civil_issues.jsonl')
        if check:
            with log.open('rb') as previous:
                expected = iter(previous)
                def append(raw):
                    if next(expected, None) != raw:
                        raise Stop('STOP_CIVIL_LEDGER_REPLAY_DIFFERS')
                summary = replay(source(end), tag, year, api, emit, append)
                if next(expected, None) is not None:
                    raise Stop('STOP_CIVIL_LEDGER_EXTRA_RECORDS')
        else:
            with log.open('xb') as stream:
                summary = replay(source(end), tag, year, api, emit, stream.write)
        summary['append_log_sha256'] = sha256(log.read_bytes()).hexdigest()
        branches.append(summary)
    if {row['key'] for row in records} != expected_keys() or len(records) != 54:
        raise Stop('STOP_EXACT_DEV54_OUTPUTS')
    manifest(data / 'manifest.json', dict(scope='CIVIL_OWN_LJ_DEV_PARITY_ONLY',
        purpose_seal=permit.seal_sha256, availability_kind='SIMULATED_REPLAY_CONTRACT',
        historical_ingestion_evidence=False, branches=branches, records=records,
        keys=54, selected_matrices=216, metrics_computed=0,
        final_panels_read=0, oracle_as_input=False), check)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ('self-test', 'preflight', 'run', 'check', 'validate'):
        group.add_argument('--' + flag, action='store_true')
    args = parser.parse_args()
    if args.self_test:
        from self_test import check
        check()
    elif args.preflight:
        preflight()
    elif args.validate:
        permit = preflight()
        from validate import validate
        validate(permit)
    else:
        run(args.check)


if __name__ == '__main__':
    try:
        main()
    except Stop as exc:
        raise SystemExit(str(exc))
