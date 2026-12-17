"""Bounded source-only S11 collector; actual network requires root freeze/grant."""
from hashlib import sha256
import argparse
import json
from . import guard as G

OUT=G.HERE/'work'
RAW=G.HERE/'raw'


def write(path,value):
    raw=(json.dumps(value,indent=2,sort_keys=True)+'\n').encode()
    with path.open('xb') as stream:stream.write(raw)


def run():
    permit=G.authorize(__file__)  # BEFORE transport/parser/body readers and OUT.
    OUT.mkdir(exist_ok=True)
    G.need(not any(OUT.iterdir()) and not RAW.exists(),'PRESERVE_PRIOR_ATTEMPT')
    write(OUT/'RUN_INTENT.json',dict(scope=G.SCOPE,permit=permit,purpose='SIX_SOURCE_DOCUMENTS_NO_MODEL'))
    RAW.mkdir()
    from .transport import fetch
    from .parser import parse
    total,records=0,[]
    try:
        for number,record in enumerate(permit['documents'],1):
            year=record['plan_year'];request=dict(number=number,method='GET',url=record['url'],
                auth=False,redirects=False,retry=False,purpose='INITIAL_ANNUAL_PLAN_AS_RECORDED')
            write(OUT/f'REQUEST_{number}.json',request)  # Durable attempt BEFORE GET.
            status,content_type,headers,body,complete=fetch(record['url'],1000000)
            for suffix,data in (('headers',headers),('body',body)):
                with (RAW/f'{year}.{suffix}').open('xb') as stream:stream.write(data)
            total+=len(body)
            G.need(len(body)<=1000000 and total<=6000000,'BODY_BYTES')
            G.need(complete is True,'INCOMPLETE_OR_OVERSIZE_BODY')
            G.need(status==200,'HTTP_STATUS_'+str(status))
            G.need(content_type.lower().startswith('text/html'),'CONTENT_TYPE')
            parsed=parse(body,record)
            parsed.update(header_sha256=sha256(headers).hexdigest(),body_bytes=len(body),
                http_status=status,content_type=content_type,request_number=number)
            write(OUT/f'{year}.json',parsed)
            records.append(dict(plan_year=year,file=f'{year}.json',sha256=G.digest(OUT/f'{year}.json'),
                body_sha256=parsed['body_sha256'],header_sha256=parsed['header_sha256'],
                intervals=len(parsed['intervals']),body_bytes=len(body)))
            print('SOURCE '+str(year)+' parsed; PENDING independent validation',flush=True)
        G.need(len(records)==6,'EXACT_SIX_COMPLETE')
        write(OUT/'manifest.json',dict(scope=G.SCOPE,permit=permit,records=records,GET_attempts=6,
            body_bytes=total,collection_complete=True,source_admitted=False,model_features=False,
            price_RV_Y_reads=0,fit=0,metrics=0,first_delivery_claim=False))
    except Exception as exc:
        write(OUT/'STOP.json',dict(scope=G.SCOPE,exception_type=type(exc).__name__,completed=len(records),
            reason=str(exc) if isinstance(exc,ValueError) and str(exc).startswith('STOP_S11_') else 'TECHNICAL_STOP',
            retry_allowed=False,source_admitted=False))
        raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group(required=True)
    modes.add_argument('--preflight',action='store_true');modes.add_argument('--run',action='store_true')
    args=parser.parse_args()
    if args.preflight:G.authorize(__file__);print('PASS S11 source gate; no network/body parser imported')
    else:run()
