"""Independent fake-git seal/root-entry guards; positive case makes no transport."""
from pathlib import Path
from unittest.mock import patch
import hashlib,json
from ..source_alfred_bulk_vxv_pilot import driver as D
from .pure import denied
HERE=Path(__file__).resolve().parent
NAMES=('PLAN.md','contract.py','transport.py','driver.py','synthetic.py','reference_bindings.json')


def run():
    review=HERE/'validation.json';repo=D.ROOT.parents[3]
    sha={n:hashlib.sha256((D.ROOT/n).read_bytes()).hexdigest() for n in NAMES}
    original_bytes=Path.read_bytes;original_text=Path.read_text
    payload=dict(passed=True,network_calls=0,primary_sha256=sha)
    def sealed(data,bad=None):
        blob=json.dumps(data).encode()
        def read_bytes(path):return blob if path==review else original_bytes(path)
        def read_text(path,*args,**kwargs):return blob.decode() if path==review else original_text(path,*args,**kwargs)
        def git(args,**kwargs):
            assert args[:2]==['git','show'] and args[2].startswith('HEAD:')
            p=repo/args[2][5:]
            return b'CHANGED' if p==bad else read_bytes(p)
        with patch.object(Path,'read_bytes',read_bytes),patch.object(Path,'read_text',read_text),patch('subprocess.check_output',git):D.sealed()
    sealed(payload)  # metadata-only fake-git positive fixture
    for p in [D.ROOT/n for n in NAMES]+[review]:denied(lambda p=p:sealed(payload,bad=p))
    for key,value in [('passed',False),('network_calls',1)]:denied(lambda key=key,value=value:sealed({**payload,key:value}))
    bad=dict(payload,primary_sha256={**sha,'contract.py':'bad'});denied(lambda:sealed(bad))
    with patch('sys.argv',['driver']),patch.object(D,'Transport',side_effect=AssertionError('transport before root flag')):
        try:D.main()
        except SystemExit:pass
        else:raise AssertionError('missing root flag accepted')
    return dict(passed=True,sealed_path_mutations=7,review_mutations=3,
        no_root_flag_denied_before_transport=True,positive_case_metadata_only=True)
