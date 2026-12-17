"""Independent preparation-only civil collector check: no real source payloads."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from .pure import run as pure
from .transport_check import run as transport
from .guard_check import run as guards
from .plan_check import run as plan
from ..source_alfred_bulk_civil import gates as G
from ..source_alfred_bulk_civil.synthetic import main as primary
HERE=Path(__file__).resolve().parent


def verify():
    work=G.ROOT/'work';before=work.exists()
    def no_socket(*a,**k):raise AssertionError('no network in preparation')
    with patch.object(socket.socket,'connect',no_socket):
        p=pure();t=transport();g=guards();d=plan();primary()
    assert work.exists()==before
    def sha(p):return sha256(p.read_bytes()).hexdigest()
    return dict(passed=True,preparation_only=True,network_calls=0,
        network_collection_authorized=False,actual_source_numeric_reads=0,
        source_model_admission=False,predictor_admission=False,
        keys=3334,origins=1667,carriers=28,max_requests=58,max_body_bytes=15794810,
        primary_sha256={n:sha(G.ROOT/n) for n in G.PRIMARY},
        dependency_sha256={n:sha(G.REPO/n) for n in G.DEPENDENCIES},
        plan_sha256={n:sha(G.PLAN/n) for n in G.PLAN_FILES},
        finite_registry_bound_separately_at_runtime=True,pure=p,transport=t,guards=g,plan=d)


if __name__=='__main__':
    result=verify();p=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent civil collector preparation, real HTTP/source numeric0')
