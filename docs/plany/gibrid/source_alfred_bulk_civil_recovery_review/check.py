"""Independent recovery preparation: exact old seal, guards, fake transport only."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from .old_metadata import verify as old_metadata
from .transport_check import run as transport
from .context_check import run as context
from .guard_check import run as guards
from ..source_alfred_bulk_civil_recovery import gates as G
from ..source_alfred_bulk_civil_recovery.synthetic import main as primary
HERE=Path(__file__).resolve().parent


def verify():
    previous=json.loads((HERE/'old_metadata.json').read_text());before=old_metadata()
    assert before==previous
    binding=G.ROOT/'old_bindings.json';assert json.loads(binding.read_text())==before['old_file_sha256']
    existed=(G.ROOT/'work').exists()
    def no_socket(*a,**k):raise AssertionError('no HTTP in recovery review')
    with patch.object(socket.socket,'connect',no_socket):
        t=transport();c=context();g=guards();primary()
    assert old_metadata()==before and (G.ROOT/'work').exists()==existed
    return dict(passed=True,preparation_only=True,network_calls=0,
        network_collection_authorized=False,actual_source_numeric_reads=0,
        source_model_admission=False,predictor_admission=False,
        primary_sha256={n:sha256((G.ROOT/n).read_bytes()).hexdigest() for n in G.PRIMARY},
        old_bindings_sha256=sha256(binding.read_bytes()).hexdigest(),
        old_full_file_set_unchanged=True,original_failure_cause='UNKNOWN',
        old_carriers=7,reused_keys=896,retry_count=1,fresh_carriers=20,
        maximum_new_requests=44,maximum_combined_requests=54,
        maximum_new_bytes=12096108,maximum_combined_bytes=12744416,
        transport=t,context=c,guards=g)


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent recovery preparation; original STOP immutable; actual HTTP/numeric0')
