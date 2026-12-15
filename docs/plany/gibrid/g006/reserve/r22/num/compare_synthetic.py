"""Exact comparison of own initial/final artificial numerical exports."""
from pathlib import Path
import gzip,json
from archive import FILES,verify_archive
from numeric import canonical
HERE=Path(__file__).resolve().parent

def run():
    a=HERE/'SYNTHETIC_EXPORT_01';b=HERE/'SYNTHETIC_EXPORT_05'
    verify_archive(a);verify_archive(b);counts={}
    for kind in FILES:
        def load(root):
            with gzip.open(root/(kind+'.jsonl.gz'),'rt') as f:return [json.loads(x) for x in f]
        left,right=load(a),load(b)
        assert len(left)==len(right)
        for x,y in zip(left,right):
            if kind=='certificates':
                x.pop('proof_ref');y.pop('proof_ref')
            if kind=='daily':
                for obj in (x,y):
                    for field in ('proofs','proof_links','mu_precision'):obj.pop(field,None)
            assert x==y,kind+' numerical change'
        counts[kind]=len(left)
    report={'status':'PASS_EXACT_NUMERIC_FIELDS','counts':counts,
            'allowed_differences':['content-addressed proof metadata','explicit mu_precision'],
            'history_opened':0,'E_opened':0}
    (HERE/'COMPACT_COMPARISON.json').write_bytes(canonical(report));print(report)
if __name__=='__main__':run()
