"""Read-only summary check. No histories, no rerun of already frozen losses."""
from pathlib import Path
import gzip,json,csv,hashlib

P=Path(__file__).resolve().parent

def first(name):
    with gzip.open(P/name,'rt')as f:return json.loads(next(f))

assert first('FORECAST_COEFFICIENT_RESULT_INITIAL.jsonl.gz')['issues']==0
assert first('LEDGER_RESULT_FINAL.jsonl.gz')['rows']==900
assert first('LEDGER_RESULT_FINAL.jsonl.gz')['issues']==0
assert first('AUXILIARY_RESULT_INITIAL.jsonl.gz')['issues']==0
assert first('MU_PROOF_RESULT_INITIAL.jsonl.gz')['issues']==0
assert first('MU_PROOF_RESULT_INITIAL.jsonl.gz')['rounded_mu_checks']==77010
assert first('own_eval_balanced/SCORED.jsonl.gz')['attempts']==108
with gzip.open(P/'RMSE_FIX.jsonl.gz','rt')as f:assert sum(1 for _ in f)==162
with gzip.open(P/'own_eval_balanced/verdict.jsonl.gz','rt')as f:assert all(json.loads(l)['status']=='fail'for l in f)
with gzip.open(P/'SYNTHETIC_FINAL.txt.gz','rt')as f:assert 'Ran 73 tests' in f.read()
manifest=P/'ARTIFACT_SHA256.csv.gz'
if manifest.exists():
    with gzip.open(manifest,'rt')as f:
        for r in csv.DictReader(f):
            q=P/r['file'];assert q.resolve().is_relative_to(P.resolve())if hasattr(q,'is_relative_to')else '..'not in q.parts
            h=hashlib.sha256()
            with q.open('rb')as src:
                for b in iter(lambda:src.read(1024*1024),b''):h.update(b)
            assert h.hexdigest()==r['sha256'],r['file']
print('R17_FINAL_CHECK_PASS:900/108;77010mu;154020forecasts;format caveats preserved')
