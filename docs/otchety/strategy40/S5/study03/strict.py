"""Audit 02 adds exact, independently verifiable score comparisons between every pair."""
import os
import signal
import shutil
import sys
import time
from study03 import runner as first,graph
from study03.source import (HOME,ROLES,PIN,SYNTH,TEMP,checked_bytes,digest,require,parse_entry,fixture)
from s503.storage import directory_sync,MIB,packed
from control05_scores import emit

OLD={'cash':'4705c9f16b360fa9f63622e46d25c652d2e69846cd9639c3b633b09b07fd8a66',
     'positive':'72e2f0fcec177731b730ca10702a4021edbbae65459e7f7d325ae52d579f2812',
     'matrix':'63bc084eadbfb05855a12ed38e49e15f2102de5fead86453e7299c106fa250dd'}


def code():
    return dict(first.code(),method=digest(checked_bytes(HOME/'PROTOCOL02.md')),diagnostic=graph.PIN)


def prior(mode,num):
    if mode=='R':
        return 0
    charge=first.prior_usage(mode,num)
    for k,pin in OLD.items():
        path,_=first.journal(k,'01')
        raw=checked_bytes(path)
        require(digest(raw)==pin,'prior receipt')
        records=[parse_entry(q) for q in raw.splitlines()]
        require(records[-1]['event']==('ERROR' if k=='matrix' else 'SUCCESS'),'terminal')
    # The cumulative reservation in the matrix publication includes both previous runs.
    return charge+max(q['charged'] for q in records if q['event']=='PUBLISHED')+MIB


def record(log,report):
    emit(log,'FIELDS',delta=report['fields'])
    for j in range(0,len(report['pairs']),16):
        emit(log,'RELATIONS',rows=report['pairs'][j:j+16])
    return dict(status=report['status'],count=report['count'],sha256=digest(packed(report)))


def validate(raw,mode):
    events=list(map(parse_entry,raw.splitlines()))
    end=events[-1]
    require(end['event']=='SUCCESS' and events[-18]['event']=='FIELDS' and
            all(q['event']=='RELATIONS' for q in events[-17:-1]),'pair checks')
    pairs=[p for q in events[-17:-1] for p in q['rows']]
    conflicts={tuple(p[k] for k in ('target','other')) for p in pairs if p['status']=='FRONT_DISAGREEMENT'}
    require(len(pairs)==242 and conflicts==(graph.EDGES if mode=='matrix' else set()),'dominance set')
    whole=dict(status='FRONT_DISAGREEMENT' if conflicts else 'AGREE',count=len(conflicts),
               pairs=pairs,fields=events[-18]['delta'])
    require(end['graph']==dict(status=whole['status'],count=len(conflicts),sha256=digest(packed(whole))),
            'graph record')
    return whole


def run(mode,num,sha=None):
    real=mode=='R'
    require(num==('01' if real else '02') and real==(sha is not None),'stage')
    log,root=first.journal(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(root),'new audit')
    start=time.monotonic()
    before=code()
    data,pin=first.grant(num,sha) if real else (None,SYNTH[mode])
    reserve=(1024 if real else 256+3*1024)*MIB
    emit(log,'START',code=before,mode=mode,num=num,pin=pin,approval=data,bound=first.MAXIMUM,reserve=reserve)
    try:
        require(first.binding()==first.code() and before==code(),'source drift')
        graph.disagreement()
        count=None
        if real:
            require(data['witness']['num']=='02','witness version')
            grants,count=first.accepted(data,before)
            for k in SYNTH:
                path,_=first.journal(k,'02')
                validate(checked_bytes(path),k)
        require(shutil.disk_usage(TEMP).free>first.MAXIMUM+reserve,'reserve')
        root.mkdir()
        directory_sync(TEMP)
        old=prior(mode,num)
        used=MIB+old
        out,files={},{}
        for role in ROLES:
            def step(book):
                require(code()==before and (not real or first.grant(num,sha)==(data,pin)),'permission drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            source=first.publication(data,grants,role) if real else fixture(mode,role)
            out[role]=first.measure(role,mode,*source,step,count)
            used,files[role]=first.write(root,root/role,out[role],used,reserve)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used)
            print(role,len(files[role]),sum(map(len,out[role].values())),used,flush=True)
        pins={role:files[role]['scores']['sha256'] for role in ROLES}
        peak,report=graph.review(mode,list(out.values()),pins)
        summary=record(log,report)
        first.verify_files(root,files)
        if real:
            require(first.grant(num,sha)==(data,pin),'approval drift')
            for role in ROLES:
                first.publication(data,first.accepted(data,before)[0],role)
        else:
            for role in ROLES:
                fixture(mode,role)
        require(code()==before and first.binding()==first.code() and log.stat().st_size<MIB//2,'changed binding')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',maximum=peak,charged=used-old,total=used,seconds=time.monotonic()-start,graph=summary)
    print(mode,max(peak.values()),digest(checked_bytes(log)),summary,flush=True)


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR']=str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
