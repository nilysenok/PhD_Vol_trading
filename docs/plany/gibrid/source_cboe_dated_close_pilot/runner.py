"""Exactly two artifact GETs; price bytes local/opaque, metadata public."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
from pathlib import Path
from hashlib import sha256
import json,os,argparse
from . import admission as A
from .contract import SERIES,TOTAL_CAP,url,metadata,need


def once(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as out:json.dump(value,out,sort_keys=True,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())


def collect(root,grant,transport):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    need(not any(root.iterdir()),'existing run/orphan; no automatic reentry')
    once(root/'RUN_INTENT.json',dict(grant=grant,created_utc=datetime.now(timezone.utc).isoformat(),
        automatic_reentry=False,source_scope='CBOE_CANONICAL_DATED_CLOSE_REPLAY_V1'))
    private=root/'local_raw';private.mkdir();(private/'.gitignore').write_text('*\n')
    def worker(series):
        once(root/'intents'/(series+'.json'),dict(series=series,url=url(series),method='GET',attempt_number=1))
        try:response=transport(series)
        except Exception as e:response=dict(body=b'',headers={},error=type(e).__name__,status=None)
        body=response.pop('body');headers=response.pop('headers')
        once(private/(series+'.headers.json'),dict(headers=headers,requested_url=response.get('requested_url'),final_url=response.get('final_url')))
        with (private/(series+'.body')).open('xb') as out:out.write(body);out.flush();os.fsync(out.fileno())
        response.update(body_sha256=sha256(body).hexdigest(),bytes=len(body))
        response.setdefault('observed_body_bytes',len(body))
        try:
            checked=metadata(series,{**response,**dict(body=body,headers=headers)})
            record=dict(accepted=True,series=series,response=response,metadata=checked)
        except Exception as e:record=dict(accepted=False,series=series,response=response,error_type=type(e).__name__,
            reason=str(e) if type(e).__name__=='Stop' else 'opaque metadata validation failure')
        for field in ('requested_url','final_url'):
            actual=response.get(field);response[field+'_matches_expected']=actual==url(series)
            response[field+'_sha256']=sha256(str(actual).encode()).hexdigest()
            if actual!=url(series):response[field]='[REJECTED_NONCANONICAL_URL]'
        once(root/'results'/(series+'.json'),record);return record
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes=[f.result() for f in [pool.submit(worker,s) for s in SERIES]]
    observed=sum(r['response']['observed_body_bytes'] for r in outcomes)
    need(len(outcomes)==2 and observed<=TOTAL_CAP,'total observed body cap')
    complete=all(r['accepted'] for r in outcomes)
    once(root/'RUN_RESULT.json',dict(metadata_complete=complete,requests=2,observed_body_bytes=observed,
        accepted=sum(r['accepted'] for r in outcomes),source_value_conversions=0,price_columns_decoded=False,
        full_static_artifacts_private=True,later_numerical_fields_opaque=True,
        first_print_certified=False,canonical_EOD_may_revise=True,ALFRED_failed_gates_unchanged=True,
        source_model_admission=False,predictor_admission=False))
    if not complete:once(root/'STOP.json',dict(reason='at least one artifact failed; no automatic repeat',requests=2))
    return complete


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--network-grant',type=Path);args=parser.parse_args()
    grant=A.authorize(args.network_grant)
    from .transport import HTTPTransport
    if not collect(A.HERE/'work',grant,HTTPTransport(args.network_grant)):raise SystemExit(1)


if __name__=='__main__':main()
