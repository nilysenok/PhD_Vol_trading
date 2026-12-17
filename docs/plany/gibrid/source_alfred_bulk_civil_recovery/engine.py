"""One explicit retry plus twenty unrequested carriers; old outputs are reused."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from pathlib import Path
from hashlib import sha256
import threading
from urllib.parse import urljoin
from .spec import OLD,REUSED,RETRY,SERIES,remaining,url,payload,artifact_allowed,FORM_RESERVE,BATCH_RESERVE
from .journal import Store,once,stamp
from .http import Session
from .context import restore
from .inputs import reuse,snapshot,digest
from ..source_alfred_bulk_civil.schema import form,metadata
from ..source_alfred_bulk_civil.engine import html_ok,save_carrier


def run(root,binding,provenance,session_factory=Session,old=OLD):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('recovery run/orphan exists; no automatic reentry')
    once(root/'RUN_INTENT.json',dict(created_utc=stamp(),kind='EXPLICIT_RECOVERY_V2',
        original_run=str(old),inherited_attempts=10,inherited_bytes=648308,
        explicit_retry=RETRY,original_failure_reason='UNKNOWN',provenance=provenance))
    once(root/'REUSED_MANIFEST.json',binding);reuse(root,binding,old)
    store=Store(root);store.initialize();stop=threading.Event()
    rows=remaining()

    def worker(series):
        session=session_factory(series,store,stop);name='CONTEXT_'+series
        try:
            state=restore(session,old/'local_raw'/series/'anonymous_cookies.txt')
            once(root/'contexts'/(series+'.json'),dict(status=state,cookie_values_published=False))
            if state!='RESTORED_ANONYMOUS_CONTEXT':
                name='FRESH_FORM_'+series;store.reserve(name,FORM_RESERVE)
                once(root/'intents'/(name+'.json'),dict(kind='CONDITIONAL_FRESH_FORM',context_status=state))
                response=session.request(name,name+'_GET','GET',url(series))
                assert html_ok(response),'fresh form status/type/challenge'
                checked=form(response['body'],series)
                once(root/'results'/(name+'.json'),dict(passed=True,metadata=checked,request=response['record']))
                store.finish(name,'ACCEPTED')
            selected=sorted((r for r in rows if r['series']==series),key=lambda r:int(r['batch']))
            for row in selected:
                if stop.is_set():return False
                name=row['batch_id'];store.reserve(name,BATCH_RESERVE)
                once(root/'intents'/(name+'.json'),dict(row=row,created_utc=stamp(),
                    kind='EXPLICIT_ONE_RETRY' if name==RETRY else 'FIRST_REQUEST',
                    attempt_number=2 if name==RETRY else 1,
                    previous_failure_result_sha256=binding[f'http_results/{RETRY}_POST.json'] if name==RETRY else None,
                    payload_sha256=sha256(payload(row)).hexdigest()))
                reply=session.request(name,name+'_POST','POST',url(series),data=payload(row))
                if reply['status']==302:
                    location=reply['headers'].get('Location',reply['headers'].get('location'));assert location
                    target=urljoin(url(series),location);assert artifact_allowed(target,series)
                    reply=session.request(name,name+'_ARTIFACT_GET','GET',target,artifact=True)
                assert reply['status']==200,'artifact status; no retries'
                assert any(x in reply['record']['content_type'] for x in ('application/zip','application/x-zip','application/octet-stream'))
                checked=metadata(reply['body'],row);save_carrier(store,row,reply,checked);store.finish(name,'ACCEPTED')
        except BaseException as error:
            stop.set();store.stop()
            once(root/'failures'/(series+'.json'),dict(reservation=name,error_type=type(error).__name__,
                reason=str(error) if isinstance(error,AssertionError) else 'see sanitized HTTP reason',created_utc=stamp()))
            if name in store.snapshot()['holds']:store.finish(name,'STOP')
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as pool:
        passed=[f.result() for f in as_completed([pool.submit(worker,s) for s in SERIES])]
    state=store.snapshot();carriers=list((root/'results').glob('*_C*.json'))
    derived=list((root/'derived').glob('*.json'))
    retry_receipt=root/'http_results'/f'{RETRY}_POST.json'
    retry_result=root/'results'/(RETRY+'.json')
    retry_attempted=(root/'intents'/(RETRY+'.json')).exists()
    retry_outcome=dict(attempt_number=2,previous_failure_result_sha256=binding[f'http_results/{RETRY}_POST.json'],
        original_reason='UNKNOWN',attempted=retry_attempted,
        new_receipt_sha256=digest(retry_receipt) if retry_receipt.exists() else None,
        new_result_sha256=digest(retry_result) if retry_result.exists() else None,
        status='ACCEPTED' if retry_result.exists() else ('STOP' if retry_attempted else 'NOT_ATTEMPTED_PEER_STOP'))
    once(root/'RETRY_OUTCOME.json',retry_outcome)
    assert snapshot(old)==binding,'old work file set/bytes changed'
    complete=retry_outcome['status']=='ACCEPTED' and all(passed) and len(carriers)==28 and len(derived)==3334 and not state['holds'] and not state['stop']
    result=dict(transport_metadata_complete=complete,carriers=len(carriers),derived_keys=len(derived),
        reused_carriers=7,new_carriers=len(carriers)-7,new_http_attempts=state['requests'],
        inherited_http_attempts=10,http_attempts=10+state['requests'],
        new_observed_body_bytes=state['done_bytes'],inherited_observed_body_bytes=648308,
        observed_body_bytes=648308+state['done_bytes'],inflight_reserved=state['holds'],
        numeric_values_parsed=False,source_model_admission=False,predictor_admission=False)
    assert result['http_attempts']<=54 and result['observed_body_bytes']<=12744416
    once(root/'RUN_RESULT.json',result);return result
