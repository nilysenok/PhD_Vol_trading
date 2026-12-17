"""Two workers/one date pair at a time; no automatic recovery or retries."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from hashlib import sha256
import json,argparse,os
from . import admission as A
from .contract import rows,key,validate,url
from ..source_alfred_bulk_parity.metadata import need

def once(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x') as out:json.dump(value,out,sort_keys=True,indent=2);out.write('\n');out.flush();os.fsync(out.fileno())

def collect(root,grant,transport):
    root=Path(root);root.mkdir(exist_ok=True,parents=True)
    need(not any(root.iterdir()),'existing run/orphan: no reentry')
    once(root/'RUN_INTENT.json',dict(grant=grant,automatic_reentry=False))
    private=root/'local_headers';private.mkdir();(private/'.gitignore').write_text('*\n')
    outcomes=[]
    def worker(r):
        k=key(r);once(root/'intents'/(k+'.json'),r)
        try:response=transport(r)
        except Exception as e:response=dict(body=b'',headers={},error=type(e).__name__,status=None)
        body=response.pop('body');headers=response.pop('headers')
        once(private/(k+'.json'),dict(headers=headers,requested_url=response.get('requested_url'),final_url=response.get('final_url')))
        (root/'bodies').mkdir(exist_ok=True)
        with (root/'bodies'/(k+'.csv')).open('xb') as stream:stream.write(body);stream.flush();os.fsync(stream.fileno())
        response['body_sha256']=sha256(body).hexdigest();response['bytes']=len(body)
        response.setdefault('observed_body_bytes',len(body))
        try:
            checked=validate(r,{**response,**dict(body=body,headers=headers)})
            record=dict(accepted=True,row=r,response=response,checked=checked)
        except Exception as e:record=dict(accepted=False,row=r,response=response,error_type=type(e).__name__,reason=str(e) if type(e).__name__=='ParityStop' else 'opaque validation failure')
        for field in ('requested_url','final_url'):
            actual=response.get(field);response[field+'_matches_expected']=actual==url(r)
            response[field+'_sha256']=sha256(str(actual).encode()).hexdigest()
            if actual!=url(r):response[field]='[REJECTED_NONCANONICAL_URL]'
        once(root/'results'/(k+'.json'),record);return record
    for phase in ('NORMAL','EXTENDED'):
        if phase=='EXTENDED' and not grant['extended_metadata_diagnostic']:break
        planned=rows(phase)
        for start in range(0,6,2):
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(worker,r) for r in planned[start:start+2]]
                pair=[f.result() for f in futures]
            outcomes.extend(pair)
            need(len(outcomes)<=12 and sum(r['response']['observed_body_bytes'] for r in outcomes)<=96012,'global probe bounds')
            if not all(r['accepted'] for r in pair):
                once(root/'STOP.json',dict(rejected_pair=phase+'_'+str(start),attempts=len(outcomes),automatic_retry=False));return False
    once(root/'RUN_RESULT.json',dict(transport_metadata_complete=True,attempts=len(outcomes),
        observed_body_bytes=sum(r['response']['observed_body_bytes'] for r in outcomes),numeric_conversions=0,
        original_future_criterion_repaired=False,source_replacement_admitted=False,source_model_admission=False,predictor_admission=False))
    return True

def main():
    p=argparse.ArgumentParser();p.add_argument('--network-admission',type=Path);args=p.parse_args()
    grant=A.authorize(args.network_admission)
    from .transport import HTTPTransport
    transport=HTTPTransport(args.network_admission)
    if not collect(A.HERE/'work',grant,transport):raise SystemExit(1)

if __name__=='__main__':main()
