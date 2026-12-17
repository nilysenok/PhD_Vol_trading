"""Offline VXV main-form label correction, original failed download retained."""
from hashlib import sha256
import json
from pathlib import Path
import sys
from docs.plany.gibrid.source_alfred_bulk_vxv_pilot.contract import form_contract
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[3]


def run(check=False):
    bindings=json.loads((ROOT/'input_bindings.json').read_text())
    stop=REPO/bindings['first_stop_file'];html=REPO/bindings['html_file']
    assert sha256(stop.read_bytes()).hexdigest()==bindings['first_stop_sha256']
    assert sha256(html.read_bytes()).hexdigest()==bindings['html_sha256']
    metadata=form_contract(html.read_bytes())
    result=dict(passed=True,http_requests=0,numeric_values_parsed=False,payload_changed=False,
        validated_form=metadata,first_stop_sha256=bindings['first_stop_sha256'],html_sha256=bindings['html_sha256'],
        source_model_admission=False,predictor_admission=False,verdict='OFFLINE_LABEL_ONLY_NO_POST_GRANT')
    target=ROOT/'label_metadata.json';encoded=(json.dumps(result,sort_keys=True,indent=2)+'\n').encode()
    if check:assert target.read_bytes()==encoded
    else:
        with target.open('xb') as stream:stream.write(encoded)
    print('PASS: VXV lin=Index label only; original STOP retained; HTTP0/numeric0')


if __name__=='__main__':run('--check' in sys.argv)
