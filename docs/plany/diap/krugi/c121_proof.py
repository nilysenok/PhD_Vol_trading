"""Execute a full generated-only C121 CHECK with before/after source bindings."""
import argparse
import resource
import subprocess
import time
from pathlib import Path
from c104_artifacts import durable_json, file_sha, canonical
from c121_provenance import ROOT, fingerprint


def produce(out):
    out = Path(out)
    if out.exists():
        raise FileExistsError('C121 proof output is immutable')
    before = fingerprint()
    out.mkdir(parents=True, exist_ok=False)
    durable_json(out/'before.json', before)
    command = ['python3', '-m', 'pytest', 'tests/diap/test_c121_pipeline.py', '-q', '-s', '--durations=12']
    started = time.monotonic()
    with (out/'CHECK.log').open('xb') as log:
        completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    after = fingerprint()
    durable_json(out/'after.json', after)
    check = dict(command=command, returncode=completed.returncode,
        elapsed_seconds=time.monotonic()-started, stdout='CHECK.log', stderr='merged CHECK.log',
        log_sha256=file_sha(out/'CHECK.log'), maxrss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    log_text = (out/'CHECK.log').read_text()
    markers = ['C121_BOTH_CASH_PASS', 'C121_BOTH_POSITIVE_PASS']
    check['integration'] = {key: log_text.count(key) for key in markers}
    passed = completed.returncode == 0 and before == after and all(
        n == 1 for n in check['integration'].values())
    proof = dict(before, status='PASS' if passed else 'FAIL', check=check,
        source_stable=before == after, history_calls=0, real_fit_calls=0, real_teacher_calls=0,
        scope='generated-only6policies/BOTH12callbacks20views; separate ROOT GO required')
    durable_json(out/'proof.json', proof)
    if not passed:
        raise ValueError('C121 generated CHECK failed or bound source/facts changed')
    return proof


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    print(canonical(produce(parser.parse_args().out)))


if __name__ == '__main__':
    main()
