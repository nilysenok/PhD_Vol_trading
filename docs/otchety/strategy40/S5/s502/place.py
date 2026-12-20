"""One physical placement of verified generated stress payloads. No historical input."""
import json
import os
import signal
import sys
import time

from s502.forecast import HOME as HERE,specs,pins,PIN
from candidate.load import (TEMP,ROLES,GIB,SERVICE,sha,payload,generator,
                            SAFETY,META,emit,require,bind,shutil)

MEASURED = '363619cdaab7a12413350ea7a73159b2c6dd62d0de076218c622d5df0ee3849d'


def place(folder,mod,role,record,log):
    from c131_budget import Budget,checked_bytes
    from c104_artifacts import directory_sync
    target = folder/role
    target.mkdir()
    directory_sync(folder)
    budget = Budget(target,limit=GIB,reserve=3*GIB,pending=GIB if role=='author' else 0)
    start = time.monotonic()
    keys = specs(role)
    bound = sum(v['charge'] for v in record['items'])
    require(len(keys)==len(record['items'])==225 and bound+SAFETY+SERVICE==record['charge']<=GIB,'quota')
    budget.plan(bound+SERVICE//2)
    emit(log,'ROLE_START',role=role,initial=budget.initial)
    files = {}
    for spec,item in zip(keys,record['items']):
        name,kind,n,_ = spec
        require((name,kind,n)==(item['name'],item['kind'],item['rows']),'source order')
        blob = payload(mod,spec)
        require(sha(blob)==item['sha'] and budget.roundup(len(blob))+META==item['charge'] and
                len(blob)==item['size'],'reproduction')
        bound -= item['charge']
        budget.plan(bound+SERVICE//2)
        key = name+'__'+kind+'.parquet'
        files[key] = budget.write(target/key,blob)
        del blob
    require(bound==0 and set(files)|{'emergency.bin'}==set(p.name for p in target.iterdir()),'inventory')
    for key,digest in files.items():
        require(sha(checked_bytes(target/key))==digest,'readback')
    budget.check()
    require(Budget.recover(target) is None,'recovery')
    emit(log,'ROLE_END',role=role,charged=budget.charged,measured=budget.observed,logical=budget.logical,
         seconds=time.monotonic()-start,count=len(files),
         files=sha(json.dumps(files,sort_keys=True).encode()))


def run(number):
    require(number=='01' and TEMP.resolve()==TEMP,'placement')
    bind()
    from r05_adapter import SOURCE
    require(sha((SOURCE/'c131_budget.py').read_bytes())==
            'ed99b8eb857af7f24549fb2e64f808a5d03a4dc7486c041e93a5c73740847161','budget pin')
    log = HERE/('place'+number+'.jsonl')
    root = TEMP/('placement502_'+number)
    require(not os.path.lexists(root),'new path')
    emit(log,'START',code=sha(b'|'.join(p.read_bytes() for p in (HERE/'forecast.py',HERE/'place.py'))),
         name=root.name,pin=MEASURED)
    try:
        raw = (HERE/'estimate01.jsonl').read_bytes()
        require(sha(raw)==MEASURED,'forecast')
        first,sa,a,sb,b,last = map(json.loads,raw.splitlines())
        require(first['code']==pins() and first['source']==PIN and last['event']=='FITS'
                and all(x['calls']==0 for x in (first,sa,a,sb,b,last)) and
                shutil.disk_usage(TEMP).free>5*GIB+SERVICE,'unavailable')
        for role,record in zip(ROLES,(sa,sb)):
            require(record['event']=='SCHEMA' and record['role']==role and
                    record['rows']==155942518 and record['specs']==json.loads(json.dumps(specs(role))),
                    'schema agreement')
        root.mkdir()
        mod = generator()
        for role,record in zip(ROLES,(a,b)):
            require(record['event']=='MEASURED' and record['role']==role and record['charge']<=GIB,'role')
            place(root,mod,role,record,log)
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS')
    print(sha(log.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(sys.argv[1])
