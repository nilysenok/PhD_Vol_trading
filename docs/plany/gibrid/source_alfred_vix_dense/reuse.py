"""Reuse only the two exact independently verified snapshots; never orphan bodies."""
from pathlib import Path
import json,hashlib
from .contract import BASE,require,key,url
from .gates import validate

PILOT=BASE/'source_alfred_vix_pilot'
REVIEW=BASE/'source_alfred_vix_review/validation.json'

def bootstrap(rows,ledger):
    signed=json.loads(REVIEW.read_text())
    require(signed['passed'] and signed['verified']==9,'pilot independent review')
    for name in ('manifest_remaining8.json','manifest_first_pair.json'):
        require(hashlib.sha256((PILOT/name).read_bytes()).hexdigest()==signed['source_sha256'][name],'pilot manifest SHA')
    source=json.loads((PILOT/'manifest_remaining8.json').read_text())['records']
    by={(r['series'],r['vintage']):r for r in source}
    selected=[r for r in rows if r['action']=='REUSE_VERIFIED_EXACT']
    require(len(selected)==2,'reuse exact count')
    for row in selected:
        old=ledger.existing(row)
        if old is not None:
            require(old['status_kind']=='ACCEPTED' and old['body_sha256']==row['reuse_sha256'],'reused result mismatch')
            continue
        r=by[(row['series'],row['vintage'])]
        expected=PILOT/r['body']
        suffix='/docs/plany/gibrid/source_alfred_vix_pilot/'+r['body']
        require(row['reuse_body'].endswith(suffix),'reuse body outside signed pilot')
        body=expected.read_bytes()
        require(hashlib.sha256(body).hexdigest()==row['reuse_sha256']==r['sha256'],'reuse body SHA')
        response=dict(requested_url=r['requested_url'],final_url=r['final_url'],status=r['status'],
            headers=r['headers'],body=body,error=r['error'],started_utc=r['request_started_utc'],
            received_utc=r['receipt_utc'],original_pilot_body_sha256=r['sha256'])
        require(response['requested_url']==url(row),'reuse query differs')
        validate(row,response)
        ledger.begin(row)
        record=ledger.finish(row,response,mode='REUSE_VERIFIED_EXACT')
        require(record['status_kind']=='ACCEPTED','reuse validation failed')
