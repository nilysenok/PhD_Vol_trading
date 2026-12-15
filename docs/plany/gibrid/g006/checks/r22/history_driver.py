"""Authorized independent R22-S only. No evaluation E capability."""
from pathlib import Path
from datetime import date
import argparse
import csv
import hashlib
import json
import traceback
import contracts
from history_source import verified_load
from history_engine import CausalReplay

HERE = Path(__file__).resolve().parent


def run(output):
    assert HERE in output.parents
    assert not output.exists(), 'never replace any primary output'
    required = {'HISTORY_ADAPTER_SYNTHETIC_01.txt': 'Ran 6 tests',
                'HISTORY_MATH_SYNTHETIC_01.txt': 'Ran 5 tests'}
    for name, count in required.items():
        text = (HERE / name).read_text()
        assert count in text and text.rstrip().endswith('OK'), 'synthetic gate'
    gate = json.loads((HERE / 'HISTORY_SYNTHETIC_GATE.json').read_text())
    assert gate['status'] == 'PASS_INDEPENDENT_SYNTHETIC'
    for name, digest in gate['code_sha256'].items():
        assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, 'code changed after gate'
    for name, digest in gate['document_sha256'].items():
        assert hashlib.sha256((HERE.parents[1] / 'reserve' / name).read_bytes()).hexdigest() == digest, 'registered document changed'
    output.mkdir()
    engine = None
    try:
        sources, signatures = verified_load()
        with (output / 'INPUT_SIGNATURES.json').open('x') as stream:
            json.dump(signatures, stream, indent=2)
        blocks = contracts.blocks()
        manifests = {}
        for branch in ['E2016', 'E2018']:
            group = [(r['block'], date.fromisoformat(r['cut']), date.fromisoformat(r['stop'])) for r in blocks if r['branch'] == branch]
            engine = CausalReplay(output / branch, branch, sources[branch], group)
            manifests[branch] = engine.run()
            engine = None
        files = [p for p in output.rglob('*') if p.is_file()]
        freeze = {'status': 'OWN_HISTORICAL_S_SEALED', 'blocks': 18,
                  'evaluations_E': 0, 'comparison_with_author': False,
                  'code_sha256': gate['code_sha256'],
                  'files': {str(p.relative_to(output)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(files)}}
        with (output / 'FROZEN_OWN.json').open('x') as stream:
            json.dump(freeze, stream, indent=2)
        print('OWN S COMPLETE AND SEALED: 18 early blocks. No evaluation E.')
    except BaseException:
        with (output / 'STOP_INITIAL.txt').open('x') as stream:
            traceback.print_exc(file=stream)
        if engine is not None:
            engine.output.close({'status': 'STOP_PARTIAL_HISTORICAL_S', 'evaluations': 0,
                                 'last_query': getattr(engine, 'last_query', None), 'count': engine.count,
                                 'code_sha256': engine.code_sha})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--historical-S-only', action='store_true', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    run(Path(args.out).resolve())
