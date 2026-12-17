"""Independent fake committed-tree A1 permissions; no raw source/NPZ access."""
from pathlib import Path
from hashlib import sha256
from unittest.mock import patch
import json
from models_v2.gl3v.gibrid import a1_input840 as A


def encoded(x):return (json.dumps(x,sort_keys=True,indent=2)+'\n').encode()
def sha(x):return sha256(x).hexdigest()
def denied(call):
    try:call()
    except (ValueError,KeyError):return
    raise AssertionError('capability mutation admitted')


def run():
    auth_path=A.DOC/'READ_AUTH.json';lock_path=A.DOC/'SOURCE_CODE_LOCK.json'
    auth=json.loads((Path(__file__).parent/'DEFAULT_READ_AUTH_BEFORE_PROCESS.json').read_text());lock=json.loads(lock_path.read_text())
    assert auth['read_allowed'] is False
    files={lock_path:lock_path.read_bytes()}
    for relative in lock['files']:
        p=A.REPO/relative;assert p.suffix not in ('.npz','.parquet');files[p]=p.read_bytes()
    keys_path=A.REPO/auth['keys_verdict'];ind_path=A.REPO/auth['keys_independent_review']
    identity_path=keys_path.parent/'BYTE_IDENTITY.json';native=A.ROOT/'civil_provider_dev/data/manifest.json'
    for p in (keys_path,ind_path,identity_path,native):files[p]=p.read_bytes()
    identity=json.loads(files[identity_path])
    for relative in identity['sealed_code_chain_sha256']:
        p=A.REPO/relative;files[p]=p.read_bytes()
    review_path=A.ROOT/'review_840_A1_process/FAKE_REVIEW_METADATA_ONLY.json'
    auth.update(read_allowed=True,independent_static_review=str(review_path.relative_to(A.REPO)),source_code_lock_sha256=sha(files[lock_path]))
    files[auth_path]=encoded(auth)
    review=dict(scope=A.SCOPE,read_allowed=True,source_code_lock_sha256=sha(files[lock_path]),auth_sha256=sha(files[auth_path]),
        keys_verdict_sha256=sha(files[keys_path]),keys_independent_review_sha256=sha(files[ind_path]),native_manifest_sha256=sha(files[native]))
    files[review_path]=encoded(review)
    def call(change=None,branch='gl3-v-gibrid',drift=None):
        live=dict(files)
        if change:
            path,field,value=change;obj=json.loads(live[path]);obj[field]=value;live[path]=encoded(obj)
            if path==auth_path:
                r=json.loads(live[review_path]);r['auth_sha256']=sha(live[path]);live[review_path]=encoded(r)
            elif path==keys_path:
                independent=json.loads(live[ind_path]);independent['source_verdict_sha256']=sha(live[keys_path]);live[ind_path]=encoded(independent)
                r=json.loads(live[review_path]);r['keys_verdict_sha256']=sha(live[keys_path]);r['keys_independent_review_sha256']=sha(live[ind_path]);live[review_path]=encoded(r)
        def read(p):
            if p not in live:raise AssertionError('unexpected nonmetadata read: '+str(p))
            return live[p]
        def git(args,**kw):
            if args[1]=='rev-parse':return str(A.REPO)+'\n'
            if args[1]=='branch':return branch+'\n'
            p=A.REPO/args[2].split(':',1)[1]
            return b'CHANGED' if p==drift else read(p)
        with patch.object(Path,'read_bytes',read),patch.object(Path,'read_text',lambda p,*a,**k:read(p).decode()),patch('subprocess.check_output',git):
            return A.preflight('process',str(A.REPO/'models_v2/gl3v/gibrid/a1_screen840.py'))
    positive=call();assert positive['scope']==A.SCOPE
    for p in files:denied(lambda p=p:call(drift=p))
    mutations=[(auth_path,'read_allowed',False),(auth_path,'scope','WRONG'),(auth_path,'endpoints',['2019-12-31']),
        (auth_path,'quality_allowed',True),(auth_path,'final_allowed',True),(auth_path,'closed_retrain_allowed',True),
        (auth_path,'availability_kind','UNQUALIFIED'),(auth_path,'source_code_lock_sha256','bad'),
        (keys_path,'source_completeness_admitted',False),(keys_path,'fixed17',[]),(keys_path,'source_quality_drop',True),
        (keys_path,'true_market_completeness',True),(keys_path,'actual_delivery_claim',True),(keys_path,'numeric_read_authorized',True),
        (keys_path,'completeness','TRUE_MARKET'),(keys_path,'columns',['rv']),(keys_path,'scope','WRONG'),
        (review_path,'read_allowed',False),(review_path,'auth_sha256','bad'),(review_path,'native_manifest_sha256','bad'),
        (ind_path,'passed',False),(ind_path,'keys_projection_verified',False),(ind_path,'source_verdict_sha256','bad')]
    for x in mutations:denied(lambda x=x:call(change=x))
    denied(lambda:call(branch='OTHER'))
    return dict(passed=True,fake_positive_metadata_only=True,sealed_path_mutations=len(files),
        capability_mutations=len(mutations)+1,actual_source_NPZ_or_target_reads=0)


if __name__=='__main__':print(run())
