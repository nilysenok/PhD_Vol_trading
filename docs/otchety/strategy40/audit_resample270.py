"""Extend the pinned S3 sample through series six without re-reading prior books."""
from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from audit_resampling import draws, inspect
from audit_progress269 import PINS, records
from audit_trend import HERE, need, saved, signed, source_folder


def prefix(rows):
    need([r['number'] for r in rows]==list(range(150,270)),'prefix order')
    for row in rows:
        need(row['event']=='VERIFIED' and row['calls']==0 and set(row['values'])==set('ABC')
             and re.fullmatch('[a-f0-9]{64}',row['pin']),'prefix receipt')
    return rows


def run(last,target):
    need(270<=last<=309 and re.fullmatch('resample'+str(last)+'_[0-9]{2}[.]jsonl',target),'scope')
    with (HERE/target).open('x') as out:
        def emit(event,**fields):
            item = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(item,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        emit('START',last=last,prior=PINS['resample269_01'],code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
             (Path(__file__).name,'audit_trend.py','audit_resampling.py','audit_progress269.py')})
        try:
            for item in prefix(records('resample269_01')):
                emit('VERIFIED',number=item['number'],pin=item['pin'],values=item['values'])
            starts = draws()
            for n in range(270,last+1):
                folder,candidates,_,_,_ = saved(n)
                pin = sha256((folder/'result.json').read_bytes()).hexdigest()
                record = json.loads(signed(source_folder(n)/f'out{n}.json',pin))
                need(candidates==record['candidates'],'source drift')
                emit('VERIFIED',number=n,pin=pin,
                     values={k:inspect(candidates[k],starts,minimum=True) for k in 'ABC'})
            emit('PASS')
        except BaseException as e:
            emit('ERROR',description=str(e)[:160])
            raise


if __name__=='__main__':
    run(int(sys.argv[1]),sys.argv[2])
