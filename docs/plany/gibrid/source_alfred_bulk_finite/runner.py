"""Actual source-only finite certificate; inaccessible before separate root grant."""
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
import argparse,json
from . import admission as A
from .finite import compare
from ..source_alfred_bulk_parity import admission as P
from ..source_alfred_bulk_parity.contract import METADATA_SCHEMA,reference_metadata
from ..source_alfred_bulk_parity.metadata import inspect,need,ParityStop

def run(grant_path):
    grant=A.authorize(grant_path)
    output=A.HERE/'ACTUAL_FINITE_CERTIFICATE.json'
    need(not output.exists(),'Original finite-certificate outcome retained')
    primary=json.loads(P.SCHEMA.read_text())
    need(primary.get('passed') is True and primary.get('numeric_values_parsed') is False,'primary schema-only state')
    refs=reference_metadata(P.BINDINGS,grant['reference_bindings_sha256'])
    for r in refs:
        metadata=P.REPO/r['source_metadata']
        need(P.sha(metadata)==r['source_metadata_sha256'],'solo metadata SHA')
        info=json.loads(metadata.read_text())
        need(info.get('status_kind')=='ACCEPTED' and info.get('status')==200,'solo accepted')
        need(info.get('series')==r['series'] and info.get('vintage')==r['vintage'],'solo identity')
        need(info.get('body_sha256')==r['body_sha256'],'solo body binding')
    blob=P.ZIP.read_bytes();need(sha256(blob).hexdigest()==grant['zip_sha256'],'frozen ZIP SHA')
    bodies={r['body']:(P.REPO/r['body']).read_bytes() for r in refs}
    for r in refs:need(sha256(bodies[r['body']]).hexdigest()==r['body_sha256'],'all solo SHA before raw CSV')
    metadata=inspect(blob,METADATA_SCHEMA)
    need(metadata['header']==primary['csv_header'],'frozen exact header')
    need(metadata['readme_sha256']==primary['readme_sha256'],'frozen README SHA')
    calls=0
    def number(x):
        nonlocal calls
        calls+=1;return Decimal(x)
    try:result=compare(blob,METADATA_SCHEMA,refs,bodies,number=number)
    except ParityStop as e:
        result=dict(passed=False,stop_reason=str(e),details=e.details,
            source_model_admission=False,predictor_admission=False)
    result.update(scope=A.SCOPE,series=METADATA_SCHEMA.series,vintages=list(METADATA_SCHEMA.vintages),
        bulk_window=[METADATA_SCHEMA.window_start,METADATA_SCHEMA.window_end],
        code_digest=A.code_digest(),zip_sha256=grant['zip_sha256'],
        reference_bindings_sha256=grant['reference_bindings_sha256'],
        original_strict_result_sha256=grant['original_strict_result_sha256'],
        numeric_decimal_calls=calls,network_requests=0,russian_target_reads=0,
        forecast_value_reads=0,quote_transforms=0,audit_only=True)
    output.write_text(json.dumps(result,indent=2)+'\n');return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--offline-grant',type=Path)
    result=run(parser.parse_args().offline_grant);print(json.dumps(result,indent=2))
    if not result['passed']:raise SystemExit(1)

if __name__=='__main__':main()
