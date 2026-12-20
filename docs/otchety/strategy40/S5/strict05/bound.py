"""Audit unchanged S5-05 books. Only matrix has an additional sealed receipt."""
import os
import shutil
import signal
import sys
import time
from pathlib import Path
from control05_scores import emit
from strict05 import recheck as second
from study05 import runner as first
from study05.source import HERE,HOME,SYNTH,PIN,CHECK,TEMP,ROLES,digest,checked_bytes,parse_entry,require
from s505.storage import directory_sync,MIB,packed

MATRIX='60f1ea73bbe6fcc485b0b151f23521f9326476e7984a37d37781ca3441af6666'


def code():
    return dict(bound=digest(checked_bytes(Path(__file__))),original=first.code(),
                supplement=second.code(),matrix=MATRIX)


def supplement(rows):
    check=second.read(second.OUT,MATRIX)
    head,bound,*parts,end=check
    require(head['event']=='START' and head['code']==second.code() and head['original']==second.OLD
            and head['diagnosis']==second.EVIDENCE and head['mode']=='matrix' and head['version']=='02'
            and all(q['calls']==0 for q in check) and end['event']=='SUCCESS'
            and end['coordinates']==4 and end['status']==second.FLAGS and end['edge_changes']==0
            and end['spent']==second.COST,'supplement receipt')
    require(bound['event']=='BOUND' and len(parts)==18 and all(q['event']=='RELATIONS' for q in parts),
            'proof set')
    pairs=[v for q in parts for v in q['rows']]
    require(pairs==second.evidence()[1] and digest(packed(pairs))==end['graph'],'exact signed pairs')
    files={q['role']:q['files'] for q in rows if q['event']=='PUBLISHED'}
    require(list(files)==list(ROLES) and files==bound['files'] and rows[-1]['event']=='ERROR' and
            rows[-1]['reason']=='''ValueError("coordinate order ('A', 'B')")''','original failure')
    return pairs,end


def witnesses(data,before):
    expected=dict(second.OLD,num='01',matrix=MATRIX)
    require(data['witness']==expected and code()==before,'synthetic witness')
    for mode,pin in second.OLD.items():
        log,root=first.journal(mode,'01')
        rows=second.read(log,pin)
        if mode!='matrix':
            first.validate(log,mode,'01',before['original'])
        else:
            require(rows[0]['code']==before['original'] and rows[0]['pin']==SYNTH[mode] and
                    rows[0]['mode']=='matrix' and all(q['calls']==0 for q in rows),'matrix proof')
            supplement(rows)
            first.verify_files(root,{q['role']:q['files'] for q in rows if q['event']=='PUBLISHED'})
    require(before==code(),'auxiliary drift')


def accepted(data,before):
    from s505.admission import Grant
    witnesses(data,before)
    act = checked_bytes(HERE.parent/'S505_COUNT_01.json')
    require(digest(act)==data['count'],'count SHA')
    count = parse_entry(act)
    require(count['event']=='PASS' and count['current']==dict(S5=9691,S6=11197) and
            count['N']==20888 and type(count['N']) is int,'count')
    pub = [q for q in count['publications'] if q['strategy']=='S5']
    require(len(pub)==2 and {q['role']:q['receipt'] for q in pub}==data['runs'],'receipt pins')
    approval = Grant('pair','01',CHECK)
    require(approval.sha==data['pair_grant'] and approval.row['runs']==data['runs'],'pair grant')
    grants = {role:Grant(role,'01',CHECK) for role in ROLES}
    require({k:g.sha for k,g in grants.items()}==data['grants'],'role grants')
    raw = checked_bytes(approval.root)
    require(digest(raw)==data['pair'],'pair digest')
    start,end = map(parse_entry,raw.splitlines())
    require(start['status']=='START' and start['proof']==PIN and start['pair']==approval.sha and
            start['grants']==[g.sha for g in grants.values()] and
            end['status']=='SUCCESS' and start['calls']==end['calls']==0 and
            all(len(end['result']['roles'][role])==17 for role in ROLES),'pair')
    return grants,count['N']


def run(mode,num,sha):
    require(mode=='R' and num=='01','R only by separate authorization')
    log,root=first.journal(mode,num)
    require(TEMP.resolve()==TEMP and not os.path.lexists(log) and not os.path.lexists(root),'new audit')
    start=time.monotonic()
    before=code()
    data,pin=first.grant(num,sha)
    reserve=1024*MIB
    emit(log,'START',code=before,mode=mode,num=num,pin=pin,approval=data,bound=first.MAXIMUM,reserve=reserve)
    try:
        require(before['original']==first.binding(),'binding')
        grants,count=accepted(data,before)
        require(shutil.disk_usage(TEMP).free>first.MAXIMUM+reserve,'reserve')
        root.mkdir()
        directory_sync(TEMP)
        used=MIB
        out,files={},{}
        for role in ROLES:
            def step(book):
                require(code()==before and first.grant(num,sha)==(data,pin),'permission drift')
                emit(log,'STEP',role=role,book=book)
            step('input')
            source=first.publication(data,grants,role)
            out[role]=first.measure(role,mode,*source,step,count)
            used,files[role]=first.write(root,root/role,out[role],used,reserve)
            emit(log,'PUBLISHED',role=role,files=files[role],charged=used)
            print(role,len(files[role]),sum(map(len,out[role].values())),used,flush=True)
        edges=first.graph(out)
        peak=first.compare(*out.values())
        first.verify_files(root,files)
        require(first.grant(num,sha)==(data,pin),'approval drift')
        for role in ROLES:
            first.publication(data,accepted(data,before)[0],role)
        require(code()==before and first.binding()==before['original'] and log.stat().st_size<MIB//2,'drift')
    except BaseException as e:
        emit(log,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
        raise
    emit(log,'SUCCESS',graph=edges,maximum=peak,charged=used,total=used,seconds=time.monotonic()-start)
    print(mode,max(peak.values()),digest(checked_bytes(log)),flush=True)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    os.environ['NUMBA_CACHE_DIR']=str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
