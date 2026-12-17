"""Actual source-only local parity, inaccessible without root offline grant."""
from pathlib import Path
from decimal import Decimal
from hashlib import sha256
import argparse,json
from . import admission as A
from .contract import METADATA_SCHEMA,reference_metadata
from .metadata import inspect,need,ParityStop
from .parity import compare
REPO=A.HERE.parents[3]


def run(grant_path):
    grant=A.authorize(grant_path)  # all actual observation bodies remain closed before this
    p=A.HERE/'ACTUAL_PARITY_RESULT.json'
    need(not p.exists(),'Original parity outcome retained; no overwrite')
    primary=json.loads(A.SCHEMA.read_text())
    need(primary.get('passed') is True and primary.get('numeric_values_parsed') is False,'primary schema-only state')
    refs=reference_metadata(A.BINDINGS,grant['reference_bindings_sha256'])
    # Reference metadata SHA checked before opening any solo value body.
    for r in refs:
        m=REPO/r['source_metadata'];need(A.sha(m)==r['source_metadata_sha256'],'solo metadata SHA')
        info=json.loads(m.read_text())
        need(info.get('status_kind')=='ACCEPTED' and info.get('status')==200,'solo accepted status')
        need(info.get('series')==r['series'] and info.get('vintage')==r['vintage'],'solo metadata identity')
        need(info.get('body_sha256')==r['body_sha256'],'solo body binding')
    blob=A.ZIP.read_bytes();need(sha256(blob).hexdigest()==grant['zip_sha256'],'frozen ZIP SHA')
    bodies={r['body']:(REPO/r['body']).read_bytes() for r in refs}
    for r in refs:need(sha256(bodies[r['body']]).hexdigest()==r['body_sha256'],'preparse all solo body SHA')
    metadata=inspect(blob,METADATA_SCHEMA)
    for k in ('header','vintage_order'):
        expected=primary['csv_header' if k=='header' else k]
        need(list(metadata[k])==expected,'primary/header/vintage drift')
    need(metadata['readme_sha256']==primary['readme_sha256'],'frozen README SHA')
    numeric_calls=0
    def number(x):
        nonlocal numeric_calls
        numeric_calls+=1;return Decimal(x)
    try:
        result=compare(blob,METADATA_SCHEMA,refs,bodies,number=number)
    except ParityStop as e:
        result=dict(passed=False,stop_reason=str(e),details=e.details,
            source_model_admission=False,predictor_admission=False)
    result.update(series=METADATA_SCHEMA.series,vintages=list(METADATA_SCHEMA.vintages),
        bulk_window=[METADATA_SCHEMA.window_start,METADATA_SCHEMA.window_end],
        exact_decimal_na=True,no_fill=True,no_tolerances=True,scope=A.SCOPE,zip_sha256=grant['zip_sha256'],reference_bindings_sha256=grant['reference_bindings_sha256'],
        code_digest=A.code_digest(),numeric_decimal_calls=numeric_calls,network_requests=0,
        russian_target_reads=0,forecast_value_reads=0,quote_transforms=0)
    p.write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--offline-grant',type=Path);a=p.parse_args()
    result=run(a.offline_grant);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
