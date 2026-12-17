"""Actual combined recovery bank metadata only; no CSV observation decoding."""
from pathlib import Path
from datetime import date,timedelta
from hashlib import sha256
from unittest.mock import patch
import json,socket,sys
from .actual_metadata import inspect
from .actual_receipts import audit
from ..source_alfred_bulk_civil_recovery_review.old_metadata import verify as old_metadata
from ..source_alfred_bulk_civil_recovery import gates as G
from ..source_alfred_bulk_civil import spec
HERE=Path(__file__).resolve().parent


def verify():
    root=G.ROOT/'work';report=json.loads((root/'RUN_RESULT.json').read_text())
    assert report['transport_metadata_complete'] is True,'do not audit incomplete/partial bank'
    binding,provenance=G.guard()
    old=old_metadata();assert old['old_file_sha256']==binding
    assert json.loads((root/'REUSED_MANIFEST.json').read_text())==binding
    intent=json.loads((root/'RUN_INTENT.json').read_text());assert intent['provenance']==provenance
    assert intent['original_failure_reason']=='UNKNOWN' and intent['explicit_retry']=='VIXCLS_C04'
    rows=spec.batches();expected={r['batch_id']:r for r in rows}
    actual={p.stem:p for p in (root/'results').glob('*_C*.json')};assert set(actual)==set(expected)
    derived={p.stem:p for p in (root/'derived').glob('*.json')}
    expected_keys={r['series']+'_'+d for r in rows for d in r['vintages'].split()}
    assert set(derived)==expected_keys and len(derived)==3334
    carriers=[];derived_count=0;old_batches=set(G.REUSED)
    for batch,row in expected.items():
        record=json.loads(actual[batch].read_text())
        assert record['kind']=='BULK_CARRIER_NETWORK' and record['status_kind']=='CARRIER_METADATA_ACCEPTED'
        assert record['series']==row['series'] and record['batch_id']==batch
        assert record['source_model_admission'] is False and record['predictor_admission'] is False
        relative=Path(record['carrier_file']);assert not relative.is_absolute() and '..' not in relative.parts
        blob=(root/relative).read_bytes();metadata=inspect(blob,row)
        assert metadata==record['metadata'] and metadata['zip_sha256']==record['carrier_sha256']
        source=G.OLD if batch in old_batches else root
        post=source/'http_results'/(batch+'_POST.json')
        receipt=json.loads(post.read_text())
        if receipt['status']==302:receipt=json.loads((source/'http_results'/(batch+'_ARTIFACT_GET.json')).read_text())
        assert receipt['status']==200 and receipt['body_sha256']==record['carrier_sha256']
        if batch in old_batches:
            assert not (root/'http_results'/(batch+'_POST.json')).exists()
            assert sha256(actual[batch].read_bytes()).hexdigest()==binding['results/'+batch+'.json']
            assert sha256(blob).hexdigest()==binding[str(relative)]
        else:
            request=json.loads((root/'intents'/(batch+'.json')).read_text())
            assert request['row']==row and request['kind']==('EXPLICIT_ONE_RETRY' if batch==G.RETRY else 'FIRST_REQUEST')
            assert request['attempt_number']==(2 if batch==G.RETRY else 1)
            assert request['previous_failure_result_sha256']==(binding['http_results/VIXCLS_C04_POST.json'] if batch==G.RETRY else None)
        for ordinal,vintage in enumerate(metadata['vintage_order'],1):
            key=row['series']+'_'+vintage;p=derived[key];d=json.loads(p.read_text())
            literal=dict(mode='DERIVED_BULK_SNAPSHOT',series=row['series'],vintage=vintage,
                origin=str(date.fromisoformat(vintage)+timedelta(days=2)),batch_id=batch,
                carrier_file=record['carrier_file'],carrier_zip_sha256=metadata['zip_sha256'],
                member=metadata['data_member'],member_sha256=metadata['member_sha256'][metadata['data_member']],
                column_name=metadata['header'][ordinal],column_ordinal=ordinal,
                carrier_window=metadata['requested_window'],logical_window=[str(date.fromisoformat(vintage)-timedelta(days=21)),vintage],
                carrier_receipt_utc=record['carrier_receipt_utc'],source_model_admission=False,predictor_admission=False)
            assert d==literal;derived_count+=1
            if batch in old_batches:assert sha256(p.read_bytes()).hexdigest()==binding['derived/'+p.name]
        carriers.append(dict(batch_id=batch,provenance='REUSED_ORIGINAL' if batch in old_batches else 'RECOVERY_NETWORK',
            ZIP_sha256=metadata['zip_sha256'],metadata_sha256=sha256(actual[batch].read_bytes()).hexdigest(),
            columns=len(metadata['vintage_order']),compressed_bytes=len(blob),uncompressed_bytes=metadata['uncompressed_bytes']))
    old_receipts=audit(G.OLD,expected_failed=['VIXCLS_C04_POST']);new_receipts=audit(root)
    assert old_receipts['attempts']==10 and old_receipts['observed_bytes']==648308
    assert report['new_http_attempts']==new_receipts['attempts']<=44
    assert report['new_observed_body_bytes']==new_receipts['observed_bytes']<=12096108
    assert report['http_attempts']==10+new_receipts['attempts']<=54
    assert report['observed_body_bytes']==648308+new_receipts['observed_bytes']<=12744416
    assert report['reused_carriers']==7 and report['new_carriers']==21 and derived_count==3334
    retry=json.loads((root/'RETRY_OUTCOME.json').read_text())
    assert retry['attempt_number']==2 and retry['status']=='ACCEPTED' and retry['attempted'] is True
    assert retry['previous_failure_result_sha256']==binding['http_results/VIXCLS_C04_POST.json']
    assert retry['original_reason']=='UNKNOWN'
    assert retry['new_receipt_sha256']==sha256((root/'http_results/VIXCLS_C04_POST.json').read_bytes()).hexdigest()
    assert retry['new_result_sha256']==sha256((root/'results/VIXCLS_C04.json').read_bytes()).hexdigest()
    assert old_metadata()==old
    return dict(passed=True,transport_metadata_only=True,carriers=carriers,keys=derived_count,
        old_receipts=old_receipts,new_receipts=new_receipts,
        original_STOP_unchanged=True,original_failure_cause='UNKNOWN',retry_lineage_verified=True,
        source_numeric_cells_parsed=0,actual_row_windows_verified=False,future_cell_masks_verified=False,
        source_model_admission=False,predictor_admission=False,network_calls=0,
        RussianY_or_forecast_reads=0,root_provenance=provenance)


if __name__=='__main__':
    with patch.object(socket.socket,'connect',side_effect=AssertionError('offline metadata audit')):result=verify()
    p=HERE/'actual_validation.json'
    if '--check' in sys.argv:assert json.loads(p.read_text())==result
    else:
        assert not p.exists(),'preserve first metadata audit'
        p.write_text(json.dumps(result,indent=2)+'\n')
    print('PASS: independent combined carrier metadata/receipt audit; source numeric/HTTP0')
