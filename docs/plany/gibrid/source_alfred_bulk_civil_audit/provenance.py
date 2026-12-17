"""Metadata-only distinct original/recovery provenance, no quote cell parsing."""
from pathlib import Path
import json
from .snapshot import sha,safe,REPO
from ..source_alfred_bulk_parity.metadata import need
REUSED={'VIXCLS_C01','VIXCLS_C02','VIXCLS_C03','VXVCLS_C01','VXVCLS_C02','VXVCLS_C03','VXVCLS_C04'}
RETRY='VIXCLS_C04'

def recovery(root):
    root=Path(root);intent=json.loads((root/'RUN_INTENT.json').read_text())
    need(intent.get('kind')=='EXPLICIT_RECOVERY_V2' and intent.get('original_failure_reason')=='UNKNOWN','explicit recovery/unknown cause')
    old=Path(intent['original_run']);need(old.resolve()==(root.parent.parent/'source_alfred_bulk_civil/work').resolve(),'original work identity')
    binding=json.loads((root/'REUSED_MANIFEST.json').read_text())
    actual={str(p.relative_to(old)):sha(p) for p in old.rglob('*') if p.is_file()}
    need(actual==binding,'complete original old file-set/bytes drift')
    ids={p.stem for p in (old/'results').glob('*_C*.json')};need(ids==REUSED,'exact7 original carrier IDs')
    for relative,digest in binding.items():
        if relative.startswith(('carriers/','results/','derived/')) and not relative.startswith('results/FORM_'):
            need(sha(safe(root,relative))==digest,'byte-exact reused evidence drift')
    outcome=json.loads((root/'RETRY_OUTCOME.json').read_text())
    failure=f'http_results/{RETRY}_POST.json'
    need(outcome.get('attempt_number')==2 and outcome.get('attempted') is True and outcome.get('status')=='ACCEPTED','controlled retry unresolved')
    need(outcome.get('original_reason')=='UNKNOWN' and outcome['previous_failure_result_sha256']==binding[failure],'retry original linkage')
    need(outcome['new_receipt_sha256']==sha(root/failure),'retry receipt SHA')
    need(outcome['new_result_sha256']==sha(root/'results'/(RETRY+'.json')),'retry result SHA')
    receipt=json.loads((root/failure).read_text());need(receipt['status'] in (200,302),'retry HTTP status')
    completion=json.loads((root/'RUN_RESULT.json').read_text())
    need(completion['reused_carriers']==7 and completion['new_carriers']==21,'distinct7old21new')
    need(completion['inherited_http_attempts']==10 and completion['inherited_observed_body_bytes']==648308,'inherited counters')
    receipts={}
    for result in sorted((root/'results').glob('*_C*.json')):
        batch=result.stem;source=old if batch in REUSED else root
        carrier=json.loads(result.read_text());post=source/'http_results'/(batch+'_POST.json')
        reply=json.loads(post.read_text());paths=[post]
        if reply['status']==302:
            terminal=source/'http_results'/(batch+'_ARTIFACT_GET.json')
            reply=json.loads(terminal.read_text());paths.append(terminal)
        need(reply['status']==200 and reply['body_sha256']==carrier['carrier_sha256'],'carrier terminal receipt identity')
        if batch in REUSED:need(not(root/'http_results'/(batch+'_POST.json')).exists(),'reused carrier fabricated network receipt')
        receipts[batch]=dict(source='ORIGINAL' if batch in REUSED else 'RECOVERY',
            files={str(p.relative_to(REPO)):sha(p) for p in paths})
    return dict(kind='EXPLICIT_RECOVERY_7OLD_21NEW',old_root=str(old.relative_to(REPO)),
        sidecars={name:sha(root/name) for name in ('RUN_INTENT.json','REUSED_MANIFEST.json','RETRY_OUTCOME.json')},
        reused_carriers=sorted(REUSED),retry=RETRY,original_failure_reason='UNKNOWN',carrier_receipts=receipts)
