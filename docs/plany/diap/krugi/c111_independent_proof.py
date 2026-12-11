"""Execute only C111 phase1 generated-row CHECK; never a market/R authority."""
import argparse
import hashlib
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[4]
BASE = Path(__file__).parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint():
    names = ('values', 'models', 'codec', 'policy', 'state', 'clock')
    files = [BASE/f'c111_{name}.py' for name in names]
    files += sorted(BASE.glob('c111_independent*.py'))
    files += [ROOT/'tests/diap/test_c111_research.py']
    contracts = ['kartochki/C111.md', 'zadaniya/C111_MODELS_PHASE1_20261211.md',
        'zadaniya/C111_CARD_DESIGN_20261211.md', 'celi_chestnyj.csv',
        'kartochki/C109.md', 'kartochki/C110.md', 'krugi/c111_design_research.md',
        'state/c111_design_research_GATES.md', 'krugi/c111_semantic_review.md',
        'state/c111_semantic_GATES.md', 'krugi/c111_card_review.md',
        'state/c111_card_review_GATES.md']
    return dict(code_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
        contract_sha256={str(Path('docs/plany/diap')/p): sha(ROOT/'docs/plany/diap'/p) for p in contracts},
        environment=dict(python=platform.python_version(), implementation=sys.implementation.name,
            cache_tag=sys.implementation.cache_tag, machine=platform.machine(), pytest=version('pytest')))


def durable(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, sort_keys=True, separators=(',', ':'))
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())


def produce(path):
    path = Path(path)
    log = path.with_suffix('.log')
    if path.exists() or log.exists():
        raise FileExistsError('Refuse replacing an immutable phase1 proof/log')
    before = fingerprint()
    command = [sys.executable, '-m', 'pytest', 'tests/diap/test_c111_research.py', '-q']
    error, code = '', None
    try:
        with log.open('xb') as output:
            code = subprocess.run(command, cwd=ROOT, stdout=output,
                stderr=subprocess.STDOUT, timeout=300).returncode
            output.flush()
            os.fsync(output.fileno())
    except BaseException:
        error = traceback.format_exc()
    after = fingerprint()
    evidence = []
    for line in log.read_text().splitlines() if log.exists() else []:
        start = line.find('{')
        if start >= 0:
            try:
                value = json.loads(line[start:])
                if value.get('scope') == 'pure_generated_toy_only':
                    evidence.append(value)
            except json.JSONDecodeError:
                pass
    passed = code == 0 and not error and before == after and len(evidence) == 1
    result = dict(status='PASS' if passed else 'FAIL', scope='C111_phase1_pure_generated_rows_only',
        before=before, after=after, before_equals_after=before == after,
        command=command, returncode=code, error=error, log_sha256=sha(log), toy=evidence,
        phase2_complete=False, real_history_permission=False,
        excluded=['SOURCE/teacher/actual labels', 'executor/book', '12callbacks18views', 'R/V'])
    durable(path, result)
    if not passed:
        raise RuntimeError('Pure phase1 CHECK failed or source/contract drifted; immutable proof retained')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    proof = produce(args.out)
    print(json.dumps(dict(status=proof['status'], scope=proof['scope'], returncode=proof['returncode'],
        before_equals_after=proof['before_equals_after'], real_history_permission=False,
        proof_sha256=sha(args.out)), sort_keys=True))


if __name__ == '__main__':
    main()
