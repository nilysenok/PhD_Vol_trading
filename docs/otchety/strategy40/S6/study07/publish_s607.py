"""S6-07 v1: one immutable descriptive publication per role, then a saved-only comparison."""
import os
from pathlib import Path
import sys
import time
import json
import resource
from io import BytesIO

from measure_s607 import (HERE,ROLES,KRUGI,TEMP,PATHS,BOOK,KEYS,require,sha,read,table,location,measure,match,select,
                   checked_bytes,parse_entry,pd)
from c104_artifacts import directory_sync
from forecast import journal,GIB
from rupture import room

COORD = HERE.parents[1]
KEYS = [*KEYS, "F","G","W","I","O"]
PAIR = HERE.parent/"trajectory/pair_s607_01.jsonl"
MAX = 256*1024**2
METHOD = 'S6-07:v1:R:MARKET_A_COUNTER_B2'
OUTPUT = {r:'S607_analysis_'+r+'_01' for r in ROLES}
PLAN = HERE/'plan01.json'
CONTEXT = ["publish_s607.py","measure_s607.py","flows_s607.py","overlap_s607.py","summary_s607.py","period_s607.py","METHOD.md","test_analysis_s607.py","PROTOCOL.md"]


def versions():
    paths = [HERE/name for name in CONTEXT]
    paths += [HERE.parent/"market"/k for k in ("cashflow.py","saved.py","relationships.py")]
    paths += [HERE.parent/k for k in ("parts01.py","units01.py","screen01.py","CARD07.md",
                "CONDITIONAL01.md","trajectory/ENTRY.md","trajectory/check_s607_01.jsonl")]
    paths += [HERE.parent/'preflight'/name for name in ('envelope.py','forecast.py','rupture.py')]
    paths += [HERE/"process_s607.py",HERE/"check_matched_s607.py"]
    paths += [HERE.parent/"trajectory"/k for k in ("pair_audit_s607.py","source_s607.py","screen_s607.py",
                                               "balance_s607.py","events_s607.py","coverage_s607.py","binary_s607.py","fractions_s607.py","matched_s607.py","gates_s607.py")]
    paths += [HERE/(stem+"_s607.py") for stem in ("trace","components","axes","finance","cohorts","night","risk","test_cohorts","test_aggregate")]
    paths += [HERE.parent/k for k in ("POWER07.md","DECISION07.md","CONTRAST07.md","BOUNDS07.md","morning/duration_s606.py","morning/balance_s606.py",
                                      "morning/coverage_s606.py","morning/matched_s606.py",
                                      "trajectory/fields_s607.py","gates_s6.py","source01.py")]
    modules = ('revision_market_author revision_market_author_book revision_market_author_io '
               'revision_market_check_core revision_market_check_labels revision_market_check_paths '
               'revision_market_check_pairs revision_market_check02 revision_market_check02_signals '
               'revision_counter_author revision_counter_check revision_counter_check_rank '
               'revision_counter_check_money c131_budget c104_artifacts c118_summary c107_independent_book c107_independent_metrics').split()
    paths += [KRUGI/(m+'.py') for m in modules]
    paths += [KRUGI.parent/'kartochki'/(name+'.md') for name in
              ('REVISION_MARKET_A','REVISION_COUNTER_B','REVISION_COUNTER_B_SCALE','ANALIZ_C131','REVISION_CYCLE')]
    require(len(set(paths))==len(paths)==77,"duplicate or missing binding")
    result={str(p):sha(checked_bytes(p)) for p in paths}
    require(result[str(HERE/"METHOD.md")]=="60eab7aa75a0edbdddea751b6658dbbf1c20d12bd97c6a16065da6ac6927aff2"
            and result[str(HERE.parent/"trajectory/check_s607_01.jsonl")]=="ff2cb9e933b46cf95e9d3bc697df7220cd772dea1e7a6f7800b0b7c4e471d122"
            and result[str(KRUGI/"c107_independent_book.py")]=="581fa1a2ddce7fb0f4da84e08d78c2af74d0c47934dabcda61cebf5c2ac76c8c"
            and result[str(KRUGI/"c107_independent_metrics.py")]=="ce608439affd0c2a0ce7fe37bbcf1257521bcc7475597830ba2097b9d97bcba5"
            and result[str(HERE.parent/"market/cashflow.py")]=="b5fb500155fff4b5a52a6b66dc02682ee598305c8f4d851ffb1bef0def25df95"
            and result[str(HERE.parent/"market/saved.py")]=="b86c867c49127088250bd88f49ea4d3f275dd201a49b7f996aa8c2de7c27944f","pins")
    return result


def claim(role,pin):
    return dict(decision='GO',method=METHOD,plan_sha256=pin,calls=0,role=role,
                out='data/run/strategy40/S6/'+OUTPUT[role])


def receipt():
    raw = checked_bytes(PAIR)
    events = list(map(parse_entry,raw.splitlines()))
    require([e['event'] for e in events]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE',
            'COUNTS','MATCH','PASS'] and events[0]['calls']==0 and events[-2]['report']['tables']==538
            and events[0]['go']==sha(checked_bytes(COORD/'S607_pair_01.json')),'pair incomplete')
    return events[0]['spec']['runs']


def evidence(role,pin):
    raw = checked_bytes(TEMP/f'S607_{role}_01/run.jsonl')
    require(sha(raw)==pin,'saved run')
    events = list(map(parse_entry,raw.splitlines()))
    require(events[-1]['event']=='SUCCESS' and events[-2]['event']=='PUBLISHED','publication')
    require(events[-2]['charged']+MAX<=3*GIB,'role remainder')
    return select(events[-2]['inventory'])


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
    test = list(map(parse_entry,checked_bytes(HERE/'synthetic01.jsonl').splitlines()))
    require(test[0]['code']==versions() and test[-1]['event']=='PASS','stale synthetic')
    data = dict(code=versions(),pair=sha(checked_bytes(PAIR)),method=METHOD,calls=0,limit=MAX,
                fixtures=sha(checked_bytes(HERE/'synthetic01.jsonl')),receipts=pins,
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
            and plan['pair']==sha(checked_bytes(PAIR)) and plan['receipts']==receipt() and
            plan['fixtures']==sha(checked_bytes(HERE/'synthetic01.jsonl')) and
            plan['files'][role]==evidence(role,plan['receipts'][role]),'wrong plan')
    path = TEMP/OUTPUT[role]
    require(path.resolve()==path and not os.path.lexists(path) and room(TEMP)>5*GIB+2*MAX,'output')
    return path,plan['files'][role],pin,permit,sha(permission)


def publish(root,frames):
    used = 1048576
    items = {}
    for key in sorted(frames):
        frame = frames[key]
        payload = frame.to_parquet(index=False,compression='zstd')
        used += len(payload)+4096
        require(used<=MAX-24*1024**2 and room(TEMP)>5*GIB+MAX+len(payload),'budget')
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
            root = TEMP/f'S607_{role}_01'/role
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
    require([e['event'] for e in events]==['START','BOUND']+['BEGIN','DONE']*25+['SUCCESS']
            and events[1]==dict(event='BOUND',role=role,count=283,calls=0) and
            [e['name'] for e in events[2:-1:2]]==[e['name'] for e in events[3:-1:2]]==list(PATHS)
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
            report = match(*books)
            require(receipts=={r:results(r,pin) for r in ROLES},'receipt change')
            emit('PASS',details=report,calls=0)
        except BaseException as e:
            emit('ERROR',reason=str(e),calls=0)
            raise


def synthetic():
    from measure_s607 import artificial
    from summary_s607 import demo
    before=versions()
    require(room(TEMP)>5*GIB+2*MAX,"synthetic reserve")
    with (HERE/"synthetic01.jsonl").open("xb") as f:
        emit=journal(f)
        from measure_s607 import WAVES
        emit("START",code=before,waves=WAVES,calls=0)
        try:
            directory_sync(HERE)
            cumulative=0
            allowance=dict.fromkeys(ROLES,0)
            for label in ("cash_01","oracle_01","matrix_01"):
                started=time.monotonic()
                emit("FIXTURE",label=label)
                values=artificial(label,emit)
                require(room(TEMP)>5*GIB+2*MAX,"synthetic reserve")
                both=[]
                for role,frames in values:
                    raw={k:t.to_parquet(index=False,compression="zstd") for k,t in frames.items()}
                    used=sum(len(value)+4096 for value in raw.values())+1048576
                    require(used<MAX-24*1024**2 and set(raw)==set(KEYS),"synthetic allocation")
                    allowance[role]+=used
                    require(allowance[role]<MAX-24*1024**2,"all in-memory samples")
                    emit("SEALED",role=role,used=used,files={k:sha(v) for k,v in raw.items()},calls=0)
                    both.append({k:pd.read_parquet(BytesIO(v)) for k,v in raw.items()})
                report=match(*both)
                summary=demo(label,both[0])
                cumulative+=sum(x["bytes"]+4096 for x in summary.values())+262144
                require(cumulative<24*1024**2,"summary reserve")
                w=both[0]["W"]
                signs={}
                for axis in ("net","move"):
                    group=w[w.axis==axis]
                    require(len(group)==516,"exact comparisons")
                    signs[axis]={k:int(group.original_sign.eq(s).sum()) for k,s in
                                 (("plus",1),("minus",-1),("zero",0))}
                    signs[axis]["absent"]=int(group.original_sign.isna().sum())
                    signs[axis]["unstable"]=int(group.stable.eq(False).sum())
                    expected=(290,226,0,0,0) if label=="matrix_01" else (0,0,0,516,0)
                    require(tuple(signs[axis].values())==expected,"signed checks")
                emit("MATCH",signs=signs,seconds=time.monotonic()-started,details=report,summary=summary,calls=0)
            require(before==versions(),"source change")
            emit("PASS",calls=0,parquet=allowance,csv=cumulative)
        except BaseException as e:
            import traceback
            emit("ERROR",message=repr(e),trace=traceback.format_exc(limit=10),calls=0)
            raise


if __name__=='__main__':
    mode, = sys.argv[1:]
    if mode=='synthetic':
        synthetic()
    elif mode=='prepare':
        prepare()
    elif mode=='compare':
        reconcile()
    else:
        run(mode)
