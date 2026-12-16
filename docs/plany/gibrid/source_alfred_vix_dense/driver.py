"""Pair-only scheduler. Synthetic transports exercise the exact production path."""
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
from threading import Event
from .contract import GateError,MAX_TOTAL,RESERVE,SERIES,require,key,url
from .storage import now


def worker(row,ledger,transport,number=None):
    ledger.begin(row)
    try:response=transport(row)
    except BaseException as e:
        response=dict(requested_url=url(row),final_url=url(row),status=None,headers={},body=b'',
            error=type(e).__name__,received_utc=now())
    return ledger.finish(row,response,number=number)

def run(rows,ledger,transport,stop=None,number=None):
    stop=stop if stop is not None else Event()
    require(len({key(r) for r in rows})==len(rows),'duplicate scheduled key')
    require(ledger.total_bytes()<=MAX_TOTAL,'existing archive body budget')
    completed=0;chunks=0;network_jobs=0
    for vintage,pair in groupby(sorted(rows,key=lambda r:(r['vintage'],r['series'])),lambda r:r['vintage']):
        pair=list(pair);require(len(pair)==2 and {r['series'] for r in pair}==set(SERIES),'date requires exact source pair')
        if stop.is_set():break
        pending=[]
        for row in pair:
            old=ledger.existing(row)
            if old is not None:require(old['status_kind']=='ACCEPTED','prior rejected attempt: STOP')
            else:pending.append(row)
        if pending:
            require(ledger.total_bytes()+RESERVE<=MAX_TOTAL,'total budget reserve: STOP before pair')
            ledger.checkpoint(dict(vintage=vintage,status='PAIR_START',pending=[key(r) for r in pending]))
            # Never submit the next date until both current workers have persisted results.
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures=[pool.submit(worker,r,ledger,transport,number) for r in pending]
                records=[f.result() for f in futures]
            network_jobs+=len(pending)
            ledger.checkpoint(dict(vintage=vintage,status='PAIR_DRAINED',results=[r['status_kind'] for r in records]))
            if any(r['status_kind']!='ACCEPTED' for r in records):
                raise GateError('STOP: pair rejected; no next pair or automatic retry')
        completed+=1
        if completed%26==0:
            chunks+=1;ledger.checkpoint(dict(status='CHUNK_26_DATES_COMPLETE',dates=completed))
    result=dict(completed_dates=completed,completed_chunks=chunks,network_jobs=network_jobs,
        interrupted=stop.is_set(),source_model_admission=False,predictor_admission=False)
    ledger.checkpoint(dict(status='INTERRUPTED' if stop.is_set() else 'RUN_COMPLETE',**result))
    return result
