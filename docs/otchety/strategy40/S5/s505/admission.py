"""Role-specific eligibility for S5-05. Historical paths are unreachable without GO, proof and BOOT."""
import os
import re
import signal
import sys
import traceback

from r05_adapter import PROJECT, DIAP, HERE, require
from r05_replay import emit,TEMP,ROLES
from r05_projection import pinned
from r05_check import pins1734
from s505.smoke import dispatch,inventory,reconcile_books,reference
from s505.storage import (Budget,checked_bytes,parse_entry,digest,packed,
                          directory_sync,BASE,PLANNED,registry,directory,canonical,goals)
from s505.reader import inspect,restore as saved
from s505.publication import Books,GIB
from c124_reference import PINS

CONTROL=HERE.parent
ACT='S505_RELEASE.md'
STAMP='f0007ef0094b7b821a8c53283ce8b636c3ee37ef1c040b7b7e0b39c771afeff4'
ORDER=(*ROLES,'pair')


def target(role,num):
    require(role in ORDER and num=='01','scope')
    return 'S505_'+role+'_'+num


def valid(value):
    return isinstance(value,str) and bool(re.fullmatch('[a-f0-9]{64}',value))


def authorize(raw,role,num,proof,agreement):
    require(valid(proof) and valid(agreement),'pins')
    name=target(role,num)
    result=parse_entry(raw)
    counters=result.get('counters')
    require(type(counters) is list and all(type(v) is int for v in counters)
            and counters==[9639+26*ORDER.index(role),11197],'count mismatch')
    pair=role=='pair'
    expected=dict(decision='GO',role=role,round='S505',calls=0 if pair else 26,
                  attempt=num,counters=counters,proof_sha256=proof,queue_sha256=agreement,
                  cutoff='2021-12-30',out='data/run/strategy40/S5/'+name+('.jsonl' if pair else ''))
    if pair:
        runs=result.get('runs')
        require(type(runs) is dict and set(runs)==set(ROLES) and all(map(valid,runs.values()))
                and len(set(runs.values()))==2,'two unique publications')
        expected['runs']=runs
    else:
        author=result.get('author_run_sha256')
        require(author is None if role=='author' else valid(author),'prior publication')
        expected['author_run_sha256']=author
    require(result==expected and type(result['calls']) is int,'no grant')
    return result


class Grant:
    def __init__(self,role,num,proof):
        require(proof.parent==HERE/'s505' and re.fullmatch('check[0-9]{2}[.]jsonl',proof.name),'CHECK')
        self.role,self.num,self.proof=role,num,proof
        self.name=target(role,num)+'.json'
        raw=checked_bytes(CONTROL/self.name)
        self.sha=digest(raw)
        self.proof_sha=digest(checked_bytes(proof))
        self.release=digest(checked_bytes(CONTROL/ACT))
        self.row=authorize(raw,role,num,self.proof_sha,self.release)
        self.root=PROJECT/self.row['out']
        self.gate()

    def gate(self):
        require(self.root.resolve()==self.root and self.root.parent==TEMP,'target path')
        pinned(CONTROL,'S604_COUNT_01.json',STAMP)
        pinned(CONTROL,ACT,self.release)
        pinned(self.proof.parent,self.proof.name,self.proof_sha)
        raw=pinned(CONTROL,self.name,self.sha)
        require(authorize(raw,self.role,self.num,self.proof_sha,self.release)==self.row,'grant changed')
        if self.role!='author':
            previous=(self.row['runs'] if self.role=='pair' else
                      {'author':self.row['author_run_sha256']})
            for k,sha in previous.items():
                root=TEMP/target(k,self.num)
                require(root.resolve()==root,'predecessor location')
                pinned(root,'run.jsonl',sha)

    def evidence(self):
        require(self.role in ROLES,'no pair inputs')
        return dict(grant=self.row,sha=self.sha,pins=dict(pins1734=pins1734(),pins118=list(PINS[self.role])))

    def inputs(self,session):
        self.gate()
        require(session.b.root==self.root/self.role and session.meta['proof']==self.evidence()
                and session.mode=='R' and session.role==self.role and not session.starts and not session.bound,
                'input identity')
        session.guard()
        boot=parse_entry(checked_bytes(session.boot))
        require(boot['attempt_id']=='BOOT' and boot['role']==self.role and boot['status']=='START' and
                boot['run_id']==session.uid and boot['provenance_sha256']==session.h,'boot')
        return (DIAP/'moex_discovery/data/final_v6/candles_10m/stocks',
                DIAP/'data/run/diap_s5_1734_R_independent_01',
                DIAP/'data/run'/f'diap_c118_{self.role}_01'/'selected')


def bookkeeping(folder,role,proof,events,uid):
    """Validate metadata and CSV, without decoding result.json or any trading table."""
    doc = folder/'selected'
    require(Budget.recover(folder) is None and re.fullmatch('[a-f0-9]{32}',uid),'run identity')
    meta = dict(role=role,mode='R',ids=list(PLANNED),round='S5-05',proof=proof,
                target_csv=goals(),synthetic=False)
    h = digest(canonical(meta).encode())
    require(checked_bytes(doc/'provenance.json')==packed(dict(provenance=meta,run_id=uid,
            provenance_sha256=h)),'provenance')
    boot = list(map(parse_entry,checked_bytes(folder/'boot.jsonl').splitlines()))
    journal = list(map(parse_entry,checked_bytes(doc/'lifecycle.jsonl').splitlines()))
    require([e['status'] for e in boot]==['START','SUCCESS'] and
            [e['status'] for e in journal]==['RUN_START']+['START','SUCCESS']*26+['RUN_SUCCESS'] and
            all(e['role']==role and e['run_id']==uid and e['provenance_sha256']==h for e in boot+journal)
            and boot[1]['completion_sha256']==journal[-1]['completion_sha256']==
                digest(checked_bytes(doc/'completion.json')),'lifecycle')
    starts = journal[1:-1:2]
    require(tuple(s['name'] for s in starts)==PLANNED and len(events)==26 and
            len({s['attempt_id'] for s in starts})==26 and
            checked_bytes(folder/'attempts.csv')==registry(starts,'R'),'registry')
    source = digest(checked_bytes(doc/'sources.json'))
    for i,(start,end,item) in enumerate(zip(starts,journal[2:-1:2],events),1):
        require(item['status']=='CALL' and item['start']==start and item['role']==role and
                item['csv']==digest(registry(starts[:i],'R')) and start['inputs']==source and
                start['strategy']=='S5' and re.fullmatch('[a-f0-9]{32}',start['attempt_id']) and
                checked_bytes(doc/directory(start)/'START.json')==packed(start) and
                all(start[k]==end[k] for k in ('attempt_id','name','strategy','inputs')),'call identity')


def receipt(grant,final=True):
    grant.gate()
    rows = list(map(parse_entry,checked_bytes(grant.root/'run.jsonl').splitlines()))
    require([e['status'] for e in rows]==['START','BOOT']+['CALL']*26+['PUBLISHED']+['SUCCESS']*final
            and rows[0]['proof']==grant.proof_sha and rows[0]['grant']==grant.sha and
            all(e['role']==grant.role for e in rows),'journal or order')
    folder = grant.root/grant.role
    pub = rows[28]
    require(pub['files']==inventory(folder) and 0<pub['charged']<2*GIB and pub['proof']==grant.evidence()
            and rows[1]['boot']==digest(checked_bytes(folder/'boot.jsonl').splitlines()[0]+b'\n')
            and len(pub['files'])==348 and sum(p.endswith('.parquet') for p in pub['files'])==288,
            'publication')
    bookkeeping(folder,grant.role,grant.evidence(),rows[2:28],rows[1]['run_id'])
    return rows


def predecessor(grant):
    if grant.role=='independent':
        first = Grant('author',grant.num,grant.proof)
        require(first.release==grant.release and first.proof_sha==grant.proof_sha,'predecessor proof')
        receipt(first)
        grant.gate()
        a,b = first.row['counters']
        require(grant.row['counters']==[a+26,b],'START counters')
    else:
        require(not os.path.lexists(TEMP/target('independent',grant.num)),'other role started')


def run(grant):
    from s505.check import verify,current
    require(not os.path.lexists(grant.root),'output reuse')
    require(grant.role in ROLES,'role')
    grant.gate()
    predecessor(grant)
    freeze = verify(grant.proof)
    grant.gate()
    grant.root.mkdir()
    directory_sync(TEMP)
    role = grant.role
    log = grant.root/'run.jsonl'
    emit(log,'START',role=role,grant=grant.sha,proof=grant.proof_sha)
    try:
        def gate():
            grant.gate()
            require(current()==freeze,'source drift')
        gate()
        folder = grant.root/role
        folder.mkdir()
        directory_sync(grant.root)
        budget = Budget(folder,limit=2*GIB,reserve=4*GIB,pending=2*GIB if role=='author' else 0)
        proof = grant.evidence()
        session = Books(budget,role,proof)
        try:
            emit(log,'BOOT',role=role,run_id=session.uid,boot=digest(checked_bytes(session.boot)))
            dispatch(session,grant.inputs(session),proof,gate,log)
            require(session.closed and session.sealed and not session.failed,'unsealed publication')
            gate()
            files = inventory(folder)
            require(sum(k.endswith('.parquet') for k in files)==288,'files')
            budget.check()
            emit(log,'PUBLISHED',role=role,proof=proof,files=files,charged=budget.charged,
                 logical=budget.logical,observed=budget.observed)
            receipt(grant,final=False)
        except BaseException as exc:
            if not session.closed:
                session.aborted(exc)
            raise
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',
             reason=repr(exc),trace=traceback.format_exc()[-1200:])
        raise
    emit(log,'SUCCESS',role=role)
    receipt(grant)


def pair(num,proof):
    from s505.check import verify,current
    approval = Grant('pair',num,proof)
    require(not os.path.lexists(approval.root),'prior comparison')
    grants = [Grant(role,num,proof) for role in ROLES]
    require(all(g.release==approval.release and g.proof_sha==approval.proof_sha for g in grants),
            'mixed approvals')
    predecessor(grants[1])
    before = verify(proof)
    journals = [receipt(g) for g in grants]
    ids = {e['start']['attempt_id'] for rows in journals for e in rows[2:-2]}
    require(len(ids)==52 and journals[0][1]['run_id']!=journals[1][1]['run_id'],'duplicate ID')
    approval.gate()
    log = approval.root
    require(not os.path.lexists(log),'prior comparison')
    emit(log,'START',calls=0,pair=approval.sha,proof=grants[0].proof_sha,grants=[g.sha for g in grants])
    try:
        hashes,readers,inputs = {},[],[]
        for grant,rows in zip(grants,journals):
            approval.gate()
            role = grant.role
            grant.gate()
            base = grant.root/role
            views,source = inspect(base,'R',role,grant.evidence(),rows[2:-2])
            require(source['run_id']==rows[1]['run_id'],'run identity')
            old = DIAP/'data/run'/f'diap_c118_{role}_01'/'selected'
            hashes[role] = reference(base,old,views[BASE],source)
            inputs.append(source['inputs'])
            readers.append(saved(base,role,views))
        result = reconcile_books(readers,inputs,hashes)
        approval.gate()
        require([receipt(g) for g in grants]==journals and current()==before,'drift')
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',calls=0,result=result)


if __name__=='__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    role,num,proof = sys.argv[1:]
    require(re.fullmatch('check[0-9]{2}[.]jsonl',proof),'proof filename')
    path = HERE/'s505'/proof
    if role=='pair':
        pair(num,path)
    else:
        run(Grant(role,num,path))
