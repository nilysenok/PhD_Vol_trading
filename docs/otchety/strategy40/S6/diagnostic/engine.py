"""One F169 pass on SHA-bound inputs, with durable per-role accounting."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time

from lock_old import FILES,HEAD,git,HERE
sys.path.insert(0,str(HERE.parent/'preflight'))
from envelope import TEMP,KRUGI,SYMBOLS,ROLES,sha,require
sys.path.insert(0,str(KRUGI))
from c131_budget import checked_bytes,parse_entry
from c104_artifacts import directory_sync
from forecast import journal,GIB
from rupture import room
from revision_stats_verify import walk
from projection import old_axes,read_proj

CODE = ['author.py','verification.py','projection.py','lock_old.py','engine.py','protocol.py','continuity.py','test_family.py','METHOD.md']
PREVIOUS = '9c88fccbee23bcbb213bc3121e54d433483345b5dadddb24d2c2e831b89ebf2c'
MAXIMUM = 8*1024**2
ORDER = ('author','check')
COORD = HERE.parents[1]


def canonical(obj):
    return (json.dumps(obj,sort_keys=True,allow_nan=False,separators=(',',':'))+'\n').encode()


def bound(path,digest):
    raw = checked_bytes(path)
    require(sha(raw)==digest,'stale evidence '+path.name)
    return raw


def modules():
    paths = [HERE/k for k in CODE]+[KRUGI/f'revision_stats_{k}.py' for k in ['author','check','verify']]
    paths += [KRUGI/'revision_time_stats.md',KRUGI.parent/'kartochki/REVISION_STATS.md',
              KRUGI.parent/'kartochki/ANALIZ_C131.md',KRUGI/'c131_budget.py',KRUGI/'c104_registry.py',KRUGI/'c104_artifacts.py']
    paths += [HERE.parent/'preflight'/x for x in ('envelope.py','forecast.py','rupture.py')]
    return {str(p):sha(checked_bytes(p)) for p in paths}


def previous():
    a,b = list(map(parse_entry,bound(HERE/'old01.jsonl',PREVIOUS).splitlines()))
    require(a==dict(event='START',calls=0,blobs=FILES,commit=HEAD)
            and b['event']=='PASS' and b['calls']==0 and set(b['sha256'])==set(FILES),'old lock')
    return b['sha256']


def immutable(key,expected):
    require(key in FILES,'wrong legacy path')
    raw = subprocess.check_output(git('cat-file','blob',FILES[key]))
    require(sha(raw)==expected[key],'Git content changed')
    return raw


def origin(keys,pins):
    results = []
    for side in ORDER:
        prefix = 'docs/plany/diap/state/revision_stats_'+side+'_01/'
        entries = list(map(parse_entry,immutable(prefix+'journal.jsonl',pins).splitlines()))
        require([e['status'] for e in entries if e['status'] not in ('EVALUATED','KEY')]==['START','SUCCESS']
                and entries[-1]['sha256']==pins[prefix+'result.json'],'old journal')
        results.append(old_axes(parse_entry(immutable(prefix+'result.json',pins)),keys))
    delta = max(walk(*results))
    return results,delta


def verify_plan(role,filename):
    require(role in ORDER and filename==HERE/'plan01.json','plan identity')
    raw = checked_bytes(filename)
    plan = parse_entry(raw)
    require(plan['method']=='C131:NET:R:F169' and plan['old']==previous() and plan['code']==modules()
            and plan['calls']==0 and plan['N0']==20534 and (plan['N'] is None or
            type(plan['N']) is int and plan['N']==20550),'frozen diagnostic')
    if plan['N'] is not None:
        from continuity import verify,ACT
        require(plan['continuity']==ACT and verify()==plan['N'],'missing count')
        for k,v in plan['continuity'].items():
            require(Path(k).name==k and k.endswith(('.md','.jsonl','.json')),'evidence path')
            bound(COORD/k,v)
    for r in ROLES:
        bound(TEMP/f'C131_{r}_02'/r/'attempts.csv',plan['attempts'][r])
    decision = dict(decision='GO',method=plan['method'],role=role,plan_sha256=sha(raw),calls=0,
                    out='data/run/strategy40/S6/F169_'+role+'_01')
    name = COORD/('F169_'+role+'_01.json')
    authorization = checked_bytes(name)
    require(canonical(parse_entry(authorization))==canonical(decision),'role authorization')
    out = TEMP/('F169_'+role+'_01')
    require(out.resolve()==out and not os.path.lexists(out) and room(TEMP)>GIB+2*MAXIMUM,'new output')
    return plan,sha(raw),out,name,sha(authorization)


def load_panel(plan):
    receipt = bound(HERE.parent/'preflight/pair02.jsonl',plan['pair'])
    pair = list(map(parse_entry,receipt.splitlines()))
    require([e['event'] for e in pair]==['START','VERIFIED','VERIFIED','REFERENCE','REFERENCE','MATCH','PASS']
            and pair[0]['receipts']==plan['receipts'] and pair[0]['calls']==0,'pair')
    streams = {}
    for branch,role in zip('AB',ROLES):
        base = TEMP/f'C131_{role}_02'
        log = list(map(parse_entry,bound(base/'run.jsonl',plan['receipts'][role]).splitlines()))
        require(log[-1]['event']=='SUCCESS' and log[-2]['event']=='PUBLISHED','C131 terminal')
        files = plan['projections'][role]
        require(len(files)==8 and all(log[-2]['files'][k]==v for k,v in files.items()),'file binding')
        streams[branch] = read_proj(base/role,files,checked_bytes)
    return streams


def compute(role,old,streams,n,mark):
    if role=='author':
        from author import evaluate
    else:
        from verification import evaluate
    value = evaluate(old,streams,n,mark)
    value.update(m=169,min_b_m=(20*169-1).bit_length(),min_b_N0=(20*20534-1).bit_length(),
                 min_b_N=None if n is None else (20*n-1).bit_length(),tickers=SYMBOLS,
                 years=list(range(2015,2022)),calls=0)
    return value


def run(role,filename):
    plan,pin,out,go,permit = verify_plan(role,filename)
    out.mkdir()
    directory_sync(TEMP)
    with (out/'journal.jsonl').open('xb') as f:
        emit = journal(f)
        emit('START',role=role,plan=pin,approval=permit,calls=0)
        t = time.monotonic()
        done = []
        stage = 'init'
        def mark(side,step,identifier):
            done.append([side,step,identifier])
        try:
            directory_sync(out)
            bound(go,permit)
            if role=='author':
                from author import legacy_keys as keys
            else:
                from verification import earlier as keys
            stage = 'previous'
            both,error = origin(keys(),plan['old'])
            stage = 'saved'
            streams = load_panel(plan)
            stage = 'F169'
            result = compute(role,both[ORDER.index(role)],streams,plan['N'],mark)
            require(len(done)==342 and len({tuple(d) for d in done})==342,'keys incomplete')
            result.update(inputs=pin,old_delta=error)
            stage = 'save'
            data = canonical(result)
            require(len(data)<MAXIMUM-65536 and room(TEMP)>GIB+MAXIMUM,'space')
            require(plan['code']==modules(),'code drift')
            bound(filename,pin)
            bound(go,permit)
            with (out/'result.json').open('xb') as report:
                require(report.write(data)==len(data),'write error')
                report.flush()
                os.fsync(report.fileno())
            directory_sync(out)
            bound(out/'result.json',sha(data))
            emit('SUCCESS',sha256=sha(data),size=len(data),seconds=time.monotonic()-t,
                 branches=2,ids=169,drops=2*169*24,masks=2*169*144,calls=0)
        except BaseException as e:
            emit('ERROR',stage=stage,kind=type(e).__name__,reason=str(e)[:150],done=done,
                 remaining='NOT_RUN',calls=0)
            raise


if __name__=='__main__':
    run(sys.argv[1],Path(sys.argv[2]).absolute())
