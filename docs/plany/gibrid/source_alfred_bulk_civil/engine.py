"""Runnable two-series/two-worker collector. Metadata only, no numeric parser."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import date,timedelta
from hashlib import sha256
from pathlib import Path
import threading
from urllib.parse import urljoin
from .http import Session
from .journal import Store,once,stamp
from .spec import SERIES,url,payload,artifact_allowed,FORM_RESERVE,BATCH_RESERVE,validate_rows
from .schema import form,metadata


def html_ok(response):
    body=response['body'].lower()
    return response['status']==200 and 'html' in response['record']['content_type'] and not any(x in body for x in
        (b'cf-chl-',b'captcha',b'verify you are human',b'access denied'))


def save_carrier(store,row,response,meta):
    batch=row['batch_id'];path=store.root/'carriers'/(batch+'.zip');path.parent.mkdir(exist_ok=True)
    with path.open('xb') as stream:
        stream.write(response['body']);stream.flush()
        import os
        os.fsync(stream.fileno())
    actual=dict(kind='BULK_CARRIER_NETWORK',status_kind='CARRIER_METADATA_ACCEPTED',batch_id=batch,
        series=row['series'],carrier_file=str(path.relative_to(store.root)),carrier_sha256=meta['zip_sha256'],
        carrier_receipt_utc=stamp(),metadata=meta,source_model_admission=False,predictor_admission=False)
    once(store.root/'results'/(batch+'.json'),actual)
    for i,d in enumerate(meta['vintage_order'],1):
        record=dict(mode='DERIVED_BULK_SNAPSHOT',series=row['series'],vintage=d,
            origin=str(date.fromisoformat(d)+timedelta(days=2)),batch_id=batch,
            carrier_file=actual['carrier_file'],carrier_zip_sha256=meta['zip_sha256'],
            member=meta['data_member'],member_sha256=meta['member_sha256'][meta['data_member']],
            column_name=meta['header'][i],column_ordinal=i,carrier_window=meta['requested_window'],
            logical_window=[str(date.fromisoformat(d)-timedelta(days=21)),d],
            carrier_receipt_utc=actual['carrier_receipt_utc'],source_model_admission=False,predictor_admission=False)
        once(store.root/'derived'/(row['series']+'_'+d+'.json'),record)


def run(root,rows,session_factory=Session,provenance=None):
    validate_rows(rows)  # all28/3334 uniqueness before any session/network
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if any(root.iterdir()):raise FileExistsError('nonempty work/orphan: no automatic reentry')
    once(root/'RUN_INTENT.json',dict(created_utc=stamp(),network_kind='PUBLIC_READ_ONLY_BULK',
        automatic_reentry=False,frozen_provenance=provenance))
    store=Store(root);store.initialize();stop=threading.Event()
    assert len(rows)==28 and {r['series'] for r in rows}==set(SERIES)

    def worker(series):
        session=session_factory(series,store,stop);name='FORM_'+series
        try:
            store.reserve(name,FORM_RESERVE)
            once(root/'intents'/(name+'.json'),dict(series=series,kind='FORM_GET',created_utc=stamp()))
            response=session.request(name,name+'_GET','GET',url(series))
            assert html_ok(response),'form status/type/challenge'
            checked=form(response['body'],series)
            once(root/'results'/(name+'.json'),dict(passed=True,metadata=checked,request=response['record']))
            store.finish(name,'ACCEPTED')
            selected=sorted((r for r in rows if r['series']==series),key=lambda r:int(r['batch']))
            assert len(selected)==14
            for row in selected:
                if stop.is_set():return False  # peer failure does not relabel an accepted prior carrier
                name=row['batch_id'];store.reserve(name,BATCH_RESERVE)
                once(root/'intents'/(name+'.json'),dict(row=row,payload_sha256=sha256(payload(row)).hexdigest(),created_utc=stamp()))
                reply=session.request(name,name+'_POST','POST',url(series),data=payload(row))
                if reply['status']==302:
                    location=reply['headers'].get('Location',reply['headers'].get('location'));assert location
                    target=urljoin(url(series),location);assert artifact_allowed(target,series),'not read-only same-origin artifact'
                    reply=session.request(name,name+'_ARTIFACT_GET','GET',target,artifact=True)
                assert reply['status']==200,'artifact status; no retries'
                assert any(x in reply['record']['content_type'] for x in ('application/zip','application/x-zip','application/octet-stream'))
                meta=metadata(reply['body'],row);save_carrier(store,row,reply,meta);store.finish(name,'ACCEPTED')
        except BaseException as error:
            stop.set();store.stop()
            once(root/'failures'/(series+'.json'),dict(reservation=name,error_type=type(error).__name__,
                reason=str(error) if isinstance(error,AssertionError) else 'opaque transport failure',created_utc=stamp()))
            snapshot=store.snapshot()
            if name in snapshot['holds']:store.finish(name,'STOP')
            return False
        return True

    passed=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures=[pool.submit(worker,s) for s in SERIES]
        for future in as_completed(futures):passed.append(future.result())
    state=store.snapshot();results=list((root/'results').glob('*_C*.json'));derived=list((root/'derived').glob('*.json'))
    complete=all(passed) and len(results)==28 and len(derived)==3334 and not state['holds'] and not state['stop']
    report=dict(transport_metadata_complete=complete,carriers=len(results),derived_keys=len(derived),
        http_attempts=state['requests'],observed_body_bytes=state['done_bytes'],inflight_reserved=state['holds'],
        numeric_values_parsed=False,source_model_admission=False,predictor_admission=False,
        orphan_policy='NO_AUTOMATIC_REENTRY_OR_REPEAT; full remaining hold is possible-byte upper bound')
    once(root/'RUN_RESULT.json',report)
    return report
