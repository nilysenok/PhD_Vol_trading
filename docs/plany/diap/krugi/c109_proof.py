"""Execute independent fake CHECK; bind before/after source, facts, environment."""
import argparse
import subprocess
import traceback
from pathlib import Path
from c104_artifacts import canonical, durable_json, file_sha
from c109_provenance import ROOT, contracts, combined_sources, environment


def fingerprint():
    return dict(code_sha256={str(p.relative_to(ROOT)): file_sha(p) for p in combined_sources()},
        contract_sha256={str(p.relative_to(ROOT)): file_sha(p) for p in contracts()},
        environment=environment(), card_sha256=file_sha(ROOT/'docs/plany/diap/kartochki/C109.md'))


def produce(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError('Refuse replacing C109 proof output')
    before = fingerprint()
    out.mkdir(parents=True, exist_ok=False)
    durable_json(out/'before.json', before)
    command = ['python3', '-m', 'pytest', 'tests/diap/test_c109_research.py', '-q']
    try:
        with (out/'CHECK.log').open('xb') as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    except BaseException as error:
        durable_json(out/'proof_failure.json', dict(status='ERROR', exception=type(error).__name__,
            message=str(error), traceback=traceback.format_exc(), history_calls=0))
        raise
    after = fingerprint()
    durable_json(out/'after.json', after)
    if completed.returncode != 0 or before != after:
        durable_json(out/'proof.json', dict(status='FAIL', returncode=completed.returncode,
            unchanged=before == after, command=command, check_log_sha256=file_sha(out/'CHECK.log')))
        raise ValueError('C109 fake CHECK failed or source/facts changed during CHECK')
    proof = dict(before, status='PASS', command=command, returncode=0,
        check_log_sha256=file_sha(out/'CHECK.log'), history_calls=0,
        scope='C109 synthetic only; separate root historical GO still required',
        real_history_permission=False,
        checked='both role fake-label/genuine weighted-ridge fits/nonzero actions/books/saved audit')
    durable_json(out/'proof.json', proof)
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    print(canonical(produce(parser.parse_args().out)))


if __name__ == '__main__':
    main()
