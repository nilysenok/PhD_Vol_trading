"""Verify own sealed S artifacts only; never calculate evaluation E."""
from pathlib import Path
import hashlib
import json
import sys

HERE = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve()
assert HERE in root.parents
freeze_path = root / 'FROZEN_OWN.json'
freeze = json.loads(freeze_path.read_text())
assert freeze['status'] == 'OWN_HISTORICAL_S_SEALED'
assert freeze['blocks'] == 18 and freeze['evaluations_E'] == 0
assert freeze['comparison_with_author'] is False
assert not (root / 'STOP_INITIAL.txt').exists()
actual = {str(p.relative_to(root)) for p in root.rglob('*')
          if p.is_file() and p != freeze_path}
assert actual == set(freeze['files'])
for name, digest in freeze['files'].items():
    assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, name
for name, digest in freeze['code_sha256'].items():
    assert hashlib.sha256((HERE / name).read_bytes()).hexdigest() == digest, name
gate = json.loads((HERE / 'HISTORY_SYNTHETIC_GATE.json').read_text())
for name, digest in gate['document_sha256'].items():
    assert hashlib.sha256((HERE.parents[1] / 'reserve' / name).read_bytes()).hexdigest() == digest, name
counts = {}
for path in sorted(root.glob('*/BLOCK_MANIFEST_*.json')):
    for key, value in json.loads(path.read_text())['counts'].items():
        counts[key] = counts.get(key, 0) + value
assert counts['issuance'] == counts['labels'] == 37264
print(json.dumps({'status': 'PASS_OWN_S_SEAL', 'files': len(actual),
                  'freeze_sha256': hashlib.sha256(freeze_path.read_bytes()).hexdigest(),
                  'counts': counts, 'E_openings': 0,
                  'author_comparison': False}, indent=2))
