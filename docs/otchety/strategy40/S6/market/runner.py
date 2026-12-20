"""C131 section 3: one immutable descriptive publication per role, then a saved-only comparison."""
import os
from pathlib import Path
import sys
import time
import json
import resource
from io import BytesIO

from saved import (HERE,ROLES,KRUGI,TEMP,PATHS,BOOK,KEYS,require,sha,read,table,location,measure,compare,
                   checked_bytes,parse_entry,pd)
from c104_artifacts import directory_sync
from forecast import journal,GIB
from rupture import room

COORD = HERE.parents[1]
PAIR = '6242a9d1bef286d9c920db24091efbea124fb467727c59712c4b01909d412c77'
MAX = 64*1024**2
METHOD = 'C131:R:MARKET_A_COUNTER_B2'
OUTPUT = {r:'C131_analysis_'+r+'_01' for r in ROLES}
PLAN = HERE/'plan01.json'
CONTEXT = ['runner.py','cashflow.py','saved.py','relationships.py','test_market.py','METHOD.md']


def versions():
    paths = [HERE/name for name in CONTEXT]
    paths += [HERE.parent/'preflight'/name for name in ('envelope.py','forecast.py','rupture.py')]
    modules = ('revision_market_author revision_market_author_book revision_market_author_io '
               'revision_market_check_core revision_market_check_labels revision_market_check_paths '
               'revision_market_check_pairs revision_market_check02 revision_market_check02_signals '
               'revision_counter_author revision_counter_check revision_counter_check_rank '
               'revision_counter_check_money c131_budget c104_artifacts').split()
    paths += [KRUGI/(m+'.py') for m in modules]
    paths += [KRUGI.parent/'kartochki'/(name+'.md') for name in
              ('REVISION_MARKET_A','REVISION_COUNTER_B','REVISION_COUNTER_B_SCALE','ANALIZ_C131','REVISION_CYCLE')]
    return {str(p):sha(checked_bytes(p)) for p in paths}


def select(files):
    keep = {'selected/result.json'}
    for policy in PATHS:
        keep.update(location(files,policy,k) for k in BOOK)
    keep.update(f for f in files if f.startswith('analysis/') and f.endswith('.parquet'))
    require(len(keep)==65,'evidence coverage')
    return {k:files[k] for k in sorted(keep)}


def claim(role,pin):
    return dict(decision='GO',method=METHOD,plan_sha256=pin,calls=0,role=role,
                out='data/run/strategy40/S6/'+OUTPUT[role])


def receipt():
    raw = checked_bytes(HERE.parent/'preflight/pair02.jsonl')
    require(sha(raw)==PAIR,'unverified pair')
    events = list(map(parse_entry,raw.splitlines()))
    require(events[-1]['event']=='PASS' and events[-2]['books']['status']=='PASS'
            and events[-2]['analysis']['status']=='PASS','pair incomplete')
    return events[0]['receipts']


def evidence(role,pin):
    raw = checked_bytes(TEMP/f'C131_{role}_02/run.jsonl')
    require(sha(raw)==pin,'saved run')
    events = list(map(parse_entry,raw.splitlines()))
    require(events[-1]['event']=='SUCCESS' and events[-2]['event']=='PUBLISHED','publication')
    return select(events[-2]['files'])


def pack(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()


def write(path,data):
    with path.open('xb') as f:
        require(f.write(data)==len(data),'write')
        f.flush()
        os.fsync(f.fileno())
    directory_sync(path.parent)
    require(sha(checked_bytes(path))==sha(data),'readback')
    return sha(data)


def prepare():
    pins = receipt()
    test = list(map(parse_entry,checked_bytes(HERE/'synthetic02.jsonl').splitlines()))
    require(test[0]['code']==versions() and test[-1]['event']=='PASS','stale synthetic')
    data = dict(code=versions(),pair=PAIR,method=METHOD,calls=0,limit=MAX,
                fixtures=sha(checked_bytes(HERE/'synthetic02.jsonl')),receipts=pins,
                files={r:evidence(r,pins[r]) for r in ROLES})
    pin = write(PLAN,pack(data))
    for role in ROLES:
        print(pack(claim(role,pin)).decode())


def authorize(role):
    require(role in ROLES,'wrong role')
    data = checked_bytes(PLAN)
    pin = sha(data)
    expected = claim(role,pin)
    permit = COORD/(OUTPUT[role]+'.json')
    permission = checked_bytes(permit)
    require(pack(parse_entry(permission))==pack(expected),'wrong authorization')
    plan = parse_entry(data)
    require(plan['method']==METHOD and plan['limit']==MAX and plan['calls']==0 and plan['code']==versions()
            and plan['pair']==PAIR and plan['receipts']==receipt() and
            plan['fixtures']==sha(checked_bytes(HERE/'synthetic02.jsonl')) and
            plan['files'][role]==evidence(role,plan['receipts'][role]),'wrong plan')
    path = TEMP/OUTPUT[role]
    require(path.resolve()==path and not os.path.lexists(path) and room(TEMP)>GIB+2*MAX,'output')
    return path,plan['files'][role],pin,permit,sha(permission)


def publish(root,frames):
    used = 1048576
    items = {}
    for key in sorted(frames):
        frame = frames[key]
        payload = frame.to_parquet(index=False,compression='zstd')
        used += len(payload)+4096
        require(used<=MAX and room(TEMP)>GIB+MAX+len(payload),'budget')
        items[key] = dict(rows=len(frame),sha=write(root/(key+'.parquet'),payload))
    return items


def run(role):
    path,files,pin,decision,permit = authorize(role)
    path.mkdir()
    directory_sync(TEMP)
    with (path/'journal.jsonl').open('xb') as f:
        emit = journal(f)
        now = time.monotonic()
        emit('START',role=role,plan=pin,calls=0,approval=permit)
        try:
            directory_sync(path)
            require(sha(checked_bytes(decision))==permit,'permission changed')
            root = TEMP/f'C131_{role}_02'/role
            frames = measure(role,root,files,emit)
            items = publish(path,frames)
            require(sha(checked_bytes(decision))==permit and authorize_closed(role,pin),'code or approval drift')
            emit('SUCCESS',files=items,seconds=time.monotonic()-now,calls=0,
                 rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        except BaseException as e:
            emit('ERROR',reason=str(e)[:250],error=type(e).__name__,remaining='NOT_RUN',calls=0)
            raise


def authorize_closed(role,pin):
    doc = checked_bytes(PLAN)
    require(sha(doc)==pin and parse_entry(doc)['code']==versions(),'source drift')
    actual = checked_bytes(COORD/(OUTPUT[role]+'.json'))
    require(pack(parse_entry(actual))==pack(claim(role,pin)),'role binding')
    return True


def results(role,pin):
    root = TEMP/OUTPUT[role]
    raw = checked_bytes(root/'journal.jsonl')
    events = list(map(parse_entry,raw.splitlines()))
    authorize_closed(role,pin)
    require([e['event'] for e in events]==['START']+['BEGIN','DONE']*7+['SUCCESS']
            and [e['name'] for e in events[1:-1:2]]==[e['name'] for e in events[2:-1:2]]==list(PATHS)
            and events[0]['role']==role and events[0]['plan']==pin and
            events[0]['approval']==sha(checked_bytes(COORD/(OUTPUT[role]+'.json'))),'bad lifecycle')
    items = events[-1]['files']
    require(set(items)==set(KEYS),'inventory')
    return sha(raw),{k+'.parquet':v['sha'] for k,v in items.items()}


def reconcile():
    pin = sha(checked_bytes(PLAN))
    receipts = {r:results(r,pin) for r in ROLES}
    with (HERE/'pair01.jsonl').open('xb') as f:
        emit = journal(f)
        emit('START',plan=pin,receipts=receipts,calls=0)
        try:
            directory_sync(HERE)
            books = [{k:table(TEMP/OUTPUT[r],receipts[r][1],k+'.parquet') for k in KEYS} for r in ROLES]
            report = compare(*books)
            require(receipts=={r:results(r,pin) for r in ROLES},'receipt change')
            emit('PASS',details=report,calls=0)
        except BaseException as e:
            emit('ERROR',reason=str(e),calls=0)
            raise


if __name__=='__main__':
    mode, = sys.argv[1:]
    if mode=='prepare':
        prepare()
    elif mode=='compare':
        reconcile()
    else:
        run(mode)
