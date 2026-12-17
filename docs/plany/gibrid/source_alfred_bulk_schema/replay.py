"""Offline metadata-only schema replay. No HTTP, CSV rows, or numeric parser."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from docs.plany.gibrid.source_alfred_bulk_pilot.contract import zip_metadata

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[3]


def run(check=False):
    bindings=json.loads((ROOT/'input_bindings.json').read_text())
    stop=REPO/bindings['first_stop_file']; artifact=REPO/bindings['artifact_file']
    assert sha256(stop.read_bytes()).hexdigest()==bindings['first_stop_sha256']
    first=json.loads(stop.read_text())
    assert first['passed'] is False and first['numeric_values_parsed'] is False
    assert first['error_reason']=='explicit README vintage section required'
    body=artifact.read_bytes()
    assert sha256(body).hexdigest()==bindings['artifact_sha256']
    result=zip_metadata(body)
    contract=ROOT.parent/'source_alfred_bulk_pilot/contract.py'
    result.update(passed=True,http_requests=0,numeric_values_parsed=False,original_STOP_retained=True,
        first_stop_sha256=bindings['first_stop_sha256'],contract_v2_sha256=sha256(contract.read_bytes()).hexdigest(),
        verdict='METADATA_ONLY_WAIT_SEPARATE_OFFLINE_PARITY_GRANT')
    encoded=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode()
    target=ROOT/'schema_metadata_v2.json'
    if check: assert target.read_bytes()==encoded
    else:
        with target.open('xb') as stream: stream.write(encoded)
    assert sha256(stop.read_bytes()).hexdigest()==bindings['first_stop_sha256']
    print('PASS offline schema metadata; HTTP0/numeric0/original STOP retained')


if __name__=='__main__': run('--check' in sys.argv)
