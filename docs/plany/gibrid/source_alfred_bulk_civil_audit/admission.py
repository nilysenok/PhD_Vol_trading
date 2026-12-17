"""Root grant for offline source audit only; source/model admission stays false."""
from pathlib import Path
from hashlib import sha256
import json,re,subprocess
from .snapshot import BASE,REPO,sha
from ..source_alfred_bulk_parity.metadata import need
HERE=Path(__file__).resolve().parent
REVIEW=BASE/'source_alfred_bulk_civil_audit_review/validation.json'
SCOPE='FULL_CIVIL_SOURCE_NUMERICAL_AUDIT_ONLY'

def code_paths():
    return sorted(list(HERE.glob('*.py'))+list((BASE/'source_alfred_bulk_civil').glob('*.py'))+
        [BASE/'source_alfred_bulk_parity'/x for x in ('metadata.py','parity.py')])
def code_digest():
    return sha256(json.dumps({str(p.relative_to(BASE)):sha(p) for p in code_paths()},sort_keys=True).encode()).hexdigest()
def authorize(path):
    need(path is not None and Path(path).exists(),'explicit source audit root grant required')
    g=json.loads(Path(path).read_text())
    expected=dict(scope=SCOPE,offline_source_numeric_audit=True,source_model_admission=False,
        predictor_admission=False,code_digest=code_digest(),review_sha256=sha(REVIEW))
    for k,v in expected.items():need(type(g.get(k)) is type(v) and g[k]==v,'audit grant '+k)
    snapshots=[]
    for name in ('bank_snapshot','v2_snapshot'):
        p=(REPO/g[name]).resolve();need(p.is_relative_to(HERE),'snapshots must be explicit local audit inputs')
        need(sha(p)==g[name+'_sha256'],'snapshot binding');snapshots.append(p)
    commit=g.get('root_commit');need(isinstance(commit,str) and re.fullmatch('[a-f0-9]{40}',commit) is not None,'root_commit')
    args=dict(cwd=REPO,capture_output=True)
    need(subprocess.run(['git','merge-base','--is-ancestor',commit,'HEAD'],**args).returncode==0,'root_commit ancestor')
    plans=[BASE/'source_alfred_bulk_civil_plan'/x for x in ('manifest.json','BATCHES.csv','KEYS.csv','ORIGINS.csv')]
    bank=json.loads(snapshots[0].read_text());v2=json.loads(snapshots[1].read_text())
    marker=(REPO/v2['checkpoint']).resolve();need(marker.is_relative_to(HERE),'local immutable V2 marker required')
    metadata_paths=[REPO/bank[k] for k in ('independent_metadata_review','independent_metadata_report')]
    paths=code_paths()+snapshots+plans+[marker]+metadata_paths+[HERE/'PLAN.md',REVIEW,BASE/'source_alfred_vix_method/DENSE_REQUESTS.csv']
    for p in paths:
        result=subprocess.run(['git','show',commit+':'+p.relative_to(REPO).as_posix()],**args)
        need(result.returncode==0 and result.stdout==p.read_bytes(),'sealed git bytes drift')
    review=json.loads(REVIEW.read_text())
    need(review.get('passed') is True and review.get('preparation_only') is True and review.get('code_digest')==code_digest(),'audit independent preparation')
    need(review.get('actual_numeric_admission') is False,'review is not runtime admission')
    return g,snapshots
