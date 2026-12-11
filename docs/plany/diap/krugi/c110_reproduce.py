"""C110 guarded R entrypoint and separate saved-only production verify."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import sys
from c104_artifacts import durable_json, canonical, directory_sync
from c110_spec import ROOT_TOKEN

ROOT = Path(__file__).resolve().parents[4]


def interrupted(signum, frame):
    raise KeyboardInterrupt('C110 interrupted by signal '+str(signum))


def run(out, parent_go, synthetic_proof, *, loader=None, operations=None,
        accounting_root=None, control_callback=None):
    if parent_go != ROOT_TOKEN:
        raise PermissionError('Separate explicit C110_ROOT_GO required before data')
    root = Path(out)
    if root.exists():
        raise FileExistsError(root)
    from c110_provenance import proof_guard
    authorization = proof_guard(synthetic_proof)
    root.mkdir(parents=True, exist_ok=False)
    proof_bytes = Path(synthetic_proof).read_bytes()
    with (root/'synthetic_proof.json').open('xb') as stream:
        stream.write(proof_bytes)
        stream.flush()
        import os
        os.fsync(stream.fileno())
    durable_json(root/'authorization.json', dict(parent_go=parent_go,
        proof_sha256=authorization['proof_sha256'], environment=authorization['environment']))
    durable_json(root/'bootstrap_START.json', dict(status='START', stage='bounded_inputs',
        proof_sha256=authorization['proof_sha256']))
    try:
        if loader is None:
            from c105_inputs import load_markets
            loader = load_markets
        full, standard, original, sources = loader()
        proof_guard(synthetic_proof)
        from c110_stage import control_descriptors, run_selected
        operations = control_descriptors() if operations is None else operations
        target = ROOT/'docs/plany/diap/cel' if accounting_root is None else Path(accounting_root)
        result = run_selected(root/'selected', full, standard, original, sources, operations,
            accounting_root=target, control_callback=control_callback,
            boundary_guard=lambda: proof_guard(synthetic_proof))
        durable_json(root/'bootstrap_SUCCESS.json', dict(status='SUCCESS', actual_callbacks=8))
        return result
    except BaseException as error:
        durable_json(root/'bootstrap_ERROR.json', dict(status='INTERRUPTED' if isinstance(
            error, (KeyboardInterrupt, SystemExit)) else 'ERROR', exception=type(error).__name__, message=str(error)))
        raise


def verify_artifacts(out):
    from c110_saved import verify_artifacts as implementation
    return implementation(out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run_parser = commands.add_parser('run')
    run_parser.add_argument('--out', required=True)
    run_parser.add_argument('--parent-go', required=True)
    run_parser.add_argument('--synthetic-proof', required=True)
    commands.add_parser('verify').add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.command == 'verify':
        result = verify_artifacts(args.out)
    else:
        signal.signal(signal.SIGTERM, interrupted)
        result = run(args.out, args.parent_go, args.synthetic_proof)
    print(canonical(result))


if __name__ == '__main__':
    main()
