"""Root's separate local numeric permission; no source/model/network admission."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from .metadata import need
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
REVIEW=BASE/'source_alfred_bulk_parity_review/validation.json'
SCHEMA=BASE/'source_alfred_bulk_schema/schema_metadata_v2.json'
SCHEMA_REVIEW=BASE/'source_alfred_bulk_pilot_review/schema_validation.json'
BINDINGS=BASE/'source_alfred_bulk_pilot/reference_bindings.json'
ZIP=BASE/'source_alfred_bulk_pilot/local_raw/2.body'
ZIP_SHA='9770f550c0f0f95134801f62fc0d2b2fd3cfda3d2f58c742da78f3d2a5a7c306'
SCOPE='VIXCLS_TWO_VINTAGE_OFFLINE_PARITY_ONLY'
REPO=HERE.parents[3]

def sealed_paths():
    return sorted(list(HERE.glob('*.py'))+[HERE/'PLAN.md',SCHEMA,SCHEMA_REVIEW,BINDINGS,REVIEW])

def committed(root_commit):
    need(isinstance(root_commit,str) and re.fullmatch(r'[0-9a-f]{40}',root_commit) is not None,'root_commit required')
    args=dict(cwd=REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',root_commit,'HEAD'],**args).returncode==0,'root_commit not ancestor')
    for p in sealed_paths():
        rel=p.relative_to(REPO).as_posix()
        result=subprocess.run(['git','show',root_commit+':'+rel],**args)
        need(result.returncode==0 and result.stdout==p.read_bytes(),'uncommitted/drifted sealed input: '+rel)


def sha(p):return sha256(Path(p).read_bytes()).hexdigest()
def code_digest():
    files={p.name:sha(p) for p in sorted(HERE.glob('*.py'))}
    return sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()

def authorize(path):
    need(path is not None and Path(path).exists(),'No explicit root offline numeric grant')
    a=json.loads(Path(path).read_text())
    expected=dict(scope=SCOPE,offline_numeric_parity_admission=True,source_model_admission=False,
        predictor_admission=False,code_digest=code_digest(),zip_sha256=ZIP_SHA,
        reference_bindings_sha256=sha(BINDINGS),primary_schema_sha256=sha(SCHEMA),
        schema_review_sha256=sha(SCHEMA_REVIEW),parity_review_sha256=sha(REVIEW))
    for k,v in expected.items():need(type(a.get(k)) is type(v) and a.get(k)==v,'offline grant binding: '+k)
    committed(a.get('root_commit'))
    review=json.loads(REVIEW.read_text());schema=json.loads(SCHEMA_REVIEW.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True,'parity review not prepared')
    need(review.get('actual_numeric_parity_admission') is False and review.get('code_digest')==code_digest(),'parity review scope/code')
    need(schema.get('passed') is True and schema.get('schema_only') is True,'independent schema review')
    need(schema.get('primary_schema_sha256')==sha(SCHEMA) and schema.get('ZIP_sha256')==ZIP_SHA,'schema/ZIP binding')
    return a
