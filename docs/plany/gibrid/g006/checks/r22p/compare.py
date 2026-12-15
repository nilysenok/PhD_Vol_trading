"""Compare only independently sealed R22-P signature tables."""
from pathlib import Path
import csv
import hashlib
import json

HERE = Path(__file__).resolve().parent
AUTHOR = HERE.parents[1] / 'reserve/r22p'
EXPECTED_TABLE = 'cb95db5f9e89c2f5dafc9e7596606827de40e2b63fa2c7e1994493d5d61e5bd4'
EXPECTED_FREEZE = '85717b4525e89d7dbd13587b98fb66d7556ee56420f1d5e9f19d1f34b8c973a5'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(AUTHOR / 'FREEZE.json') == EXPECTED_FREEZE
own_seal = json.loads((HERE / 'FROZEN_OWN.json').read_text())
author_seal = json.loads((AUTHOR / 'FREEZE.json').read_text())
assert own_seal['files']['signatures.csv'] == EXPECTED_TABLE
assert author_seal['files']['SIGNATURES.csv'] == EXPECTED_TABLE
assert sha(HERE / 'signatures.csv') == EXPECTED_TABLE
assert sha(AUTHOR / 'SIGNATURES.csv') == EXPECTED_TABLE

def rows(path):
    with path.open(newline='') as stream:
        reader = csv.DictReader(stream)
        assert reader.fieldnames == ['end', 'ticker', 'rows', 'sha256']
        return list(reader)

own = rows(HERE / 'signatures.csv')
other = rows(AUTHOR / 'SIGNATURES.csv')
assert len(own) == len(other) == 34
assert len({(x['end'], x['ticker']) for x in own}) == 34
assert own == sorted(own, key=lambda x: (x['end'], x['ticker']))
assert own == other
result = {'status': 'PASS_EXACT', 'records': 34, 'fields': 4,
          'value_comparisons': 136, 'byte_equal': True,
          'signatures_sha256': EXPECTED_TABLE, 'author_freeze_sha256': EXPECTED_FREEZE,
          'own_seal_sha256': sha(HERE / 'FROZEN_OWN.json'),
          'evaluations': 0, 'forecasts': 0, 'source_reopened': False}
with (HERE / 'COMPARISON.json').open('x') as stream:
    json.dump(result, stream, indent=2)
    stream.write('\n')
print('PASS: 34 rows, all 136 fields and complete CSV bytes exact; both seals verified.')
