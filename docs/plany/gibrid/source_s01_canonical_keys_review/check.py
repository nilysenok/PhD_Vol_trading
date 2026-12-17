"""Independent fake-purpose keys grant and projection-column isolation; no actual source."""
from pathlib import Path
from unittest.mock import patch
import json,sys,socket
from ..source_s01_canonical_keys import guard as G,reader as R,run as Runner
from .corner_check import check as corners
HERE=Path(__file__).resolve().parent

def denied(fn):
    try:fn()
    except R.Stop:return
    raise AssertionError('unsafe keys purpose accepted')

def check():
    original_text=Path.read_text;original_bytes=Path.read_bytes
    auth=json.loads((G.HERE/'READ_AUTH.json').read_text());assert auth['keys_projection_allowed'] is False
    review=dict(passed=True,preparation_only=True,keys_projection_allowed=False,code_digest=G.code_digest())
    def scenario(mutate=None,bad=None):
        a={**auth,'keys_projection_allowed':True};a.update(mutate or {})
        def bytes_(p):return json.dumps(a).encode() if p==G.HERE/'READ_AUTH.json' else json.dumps(review).encode() if p==G.REVIEW else original_bytes(p)
        def text(p,*args,**kwargs):
            if p==G.HERE/'ROOT_KEYS_GRANT.json':return json.dumps(grant)
            if p in (G.HERE/'READ_AUTH.json',G.REVIEW):return bytes_(p).decode()
            return original_text(p,*args,**kwargs)
        with patch.object(Path,'read_bytes',bytes_),patch.object(Path,'read_text',text),patch.object(G.subprocess,'check_output',return_value='gl3-v-gibrid\n'):
            grant=dict(scope=G.SCOPE,keys_projection_allowed=True,byte_hash_verification_allowed=True,numeric_read_authorized=False,model_admission=False,code_digest=G.code_digest(),authorization_sha256=G.sha(G.HERE/'READ_AUTH.json'),identity_sha256=G.sha(G.HERE/'BYTE_IDENTITY.json'),universe_sha256=G.sha(G.HERE/'UNIVERSE.json'),independent_review_sha256=G.sha(G.REVIEW),root_commit='a'*40)
            def frozen(p,c):
                assert c=='a'*40
                if p==bad:raise R.Stop('uncommitted source-purpose bytes')
            with patch.object(G,'frozen',frozen),patch.object(G.subprocess,'run') as ancestor:
                ancestor.return_value.returncode=0;return G.authorize()
    with patch.object(socket.socket,'connect',side_effect=AssertionError('no network')) as network:
        scenario()
        for field,value in [('keys_projection_allowed',False),('numeric_read_authorized',True),('model_admission',True),('columns',['date','ticker','rv']),('endpoints',['2025-12-31'])]:denied(lambda field=field,value=value:scenario({field:value}))
        for file in list(G.HERE.glob('*.py'))+[G.HERE/x for x in ('PLAN.md','READ_AUTH.json','BYTE_IDENTITY.json','UNIVERSE.json')]+[G.REVIEW]:denied(lambda file=file:scenario(bad=file))
        with patch.object(Runner,'byte_sha',side_effect=AssertionError('source bytes before permit')),patch.object(Runner,'project',side_effect=AssertionError('keys before permit')):denied(Runner.run)
        corners();network.assert_not_called()
    universe=json.loads((G.HERE/'UNIVERSE.json').read_text());assert G.sha(G.ROOT/universe['source_metadata'])==universe['source_metadata_sha256']
    result=dict(passed=True,preparation_only=True,keys_projection_allowed=False,numeric_read_authorized=False,model_admission=False,actual_source_key_reads=0,actual_RV_jump_Y_decodes=0,actual_source_byte_reads=0,toy_Parquet_only=True,exact_ns_and_endday_rejection=True,global_null_date_audit=False,null_dates_not_assigned_to_period=True,code_digest=G.code_digest(),source_sha256={p.name:G.sha(p) for p in sorted(G.HERE.glob('*.py'))},plan_sha256=G.sha(G.HERE/'PLAN.md'),metadata_sha256={n:G.sha(G.HERE/n) for n in ('READ_AUTH.json','BYTE_IDENTITY.json','UNIVERSE.json')})
    target=HERE/'validation.json'
    if '--check' in sys.argv:assert json.loads(target.read_text())==result
    else:target.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS independent S01 keys-only preparation; actualkeys/RV/sourcebytes0')

if __name__=='__main__':check()
