"""Metadata-only purpose admission before Arrow imports or source key reads."""
from pathlib import Path
from hashlib import sha256
from dataclasses import dataclass
import json,subprocess,re
from .reader import Stop,need,ENDS,COLUMNS
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[3]
EXPECTED_ROOT=Path('/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_gibrid')
SCOPE='S01_CANONICAL_KEYS_AS_STORED_DEV_ONLY';TOKEN=object()
REVIEW=HERE.parent/'source_s01_canonical_keys_review/validation.json'
@dataclass(frozen=True)
class Permit:
    scope:str
    code_digest:str
    token:object

def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def code_digest():return sha256(json.dumps({p.name:sha(p) for p in sorted(HERE.glob('*.py'))},sort_keys=True).encode()).hexdigest()
def frozen(p,commit):
    r=subprocess.run(['git','show',commit+':'+p.relative_to(ROOT).as_posix()],cwd=ROOT,capture_output=True)
    need(r.returncode==0 and r.stdout==p.read_bytes(),'STOP_UNCOMMITTED_METADATA_OR_CODE')
def authorize():
    need(ROOT.resolve()==EXPECTED_ROOT,'STOP_WORKTREE')
    need(subprocess.check_output(['git','branch','--show-current'],cwd=ROOT,text=True).strip()=='gl3-v-gibrid','STOP_BRANCH')
    auth=json.loads((HERE/'READ_AUTH.json').read_text())
    need(auth.get('keys_projection_allowed') is True,'STOP_KEYS_READ_NOT_AUTHORIZED')
    need(auth.get('scope')==SCOPE and auth.get('columns')==COLUMNS and auth.get('endpoints')==list(ENDS.values()),'STOP_SCOPE_COLUMNS_ENDPOINTS')
    need(auth.get('numeric_read_authorized') is False and auth.get('model_admission') is False,'STOP_FORBIDDEN_CAPABILITIES')
    grant=json.loads((HERE/'ROOT_KEYS_GRANT.json').read_text());identity=json.loads((HERE/'BYTE_IDENTITY.json').read_text());universe=json.loads((HERE/'UNIVERSE.json').read_text())
    expected=dict(scope=SCOPE,keys_projection_allowed=True,byte_hash_verification_allowed=True,numeric_read_authorized=False,model_admission=False,
        code_digest=code_digest(),authorization_sha256=sha(HERE/'READ_AUTH.json'),identity_sha256=sha(HERE/'BYTE_IDENTITY.json'),
        universe_sha256=sha(HERE/'UNIVERSE.json'),independent_review_sha256=sha(REVIEW))
    for k,v in expected.items():need(type(grant.get(k)) is type(v) and grant[k]==v,'STOP_ROOT_KEYS_GRANT:'+k)
    need(identity.get('source_file_sha256')=='95321bce688416eea91da83525a3694a168911108e29785bf07f542489abc66e','STOP_SOURCE_IDENTITY')
    source=ROOT.parent/'PhD_Vol_trading_gl3v_xgb/data/regen/gl3v/XGBTIK/period2/matrica_234_period2.parquet'
    need(Path(identity['source_path']).resolve()==source.resolve(),'STOP_SOURCE_PATH')
    review=json.loads(REVIEW.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True and review.get('code_digest')==code_digest(),'STOP_INDEPENDENT_PREPARATION')
    need(review.get('keys_projection_allowed') is False,'STOP_REVIEW_IS_NOT_RUNTIME_GRANT')
    c=grant.get('root_commit');need(isinstance(c,str) and re.fullmatch('[a-f0-9]{40}',c) is not None,'STOP_ROOT_COMMIT')
    need(subprocess.run(['git','merge-base','--is-ancestor',c,'HEAD'],cwd=ROOT,capture_output=True).returncode==0,'STOP_ROOT_NOT_ANCESTOR')
    files=list(HERE.glob('*.py'))+[HERE/n for n in ('PLAN.md','READ_AUTH.json','BYTE_IDENTITY.json','UNIVERSE.json')]+[REVIEW]
    for p in files:frozen(p,c)
    for rel,digest in identity['sealed_code_chain_sha256'].items():need(sha(ROOT/rel)==digest,'STOP_SOURCE_CODE_CHAIN');frozen(ROOT/rel,c)
    return Permit(SCOPE,code_digest(),TOKEN),identity,universe
