"""Approved S501 executions only. No raw market read before role-specific GO and durable BOOT."""
import os
import re
import signal
import sys
import traceback

from r05_adapter import PROJECT, DIAP, HERE, require
from r05_replay import emit,TEMP,ROLES
from r05_projection import pinned
from r05_check import pins1734
from candidate.livecheck import dispatch,inventory,reconcile_books,reference
from candidate.storage import (Books,Budget,checked_bytes,parse_entry,digest,packed,MIB,
                               directory_sync,BASE,PLANNED)
from candidate.reader import inspect,restore as saved
from c124_reference import PINS

CONTROL = HERE.parent
ACT = 'S501_RELEASE.md'
GIB = 1024*MIB


def target(role,num):
    require(role in ROLES and re.fullmatch('[0-9]{2}',num) and num!='00','scope')
    return 'S501_'+role+'_'+num


def authorize(raw,role,num,proof,agreement):
    require(all(re.fullmatch('[0-9a-f]{64}',s) for s in (proof,agreement)),'pins')
    name = target(role,num)
    result = parse_entry(raw)
    counters = result.get('counters')
    require(type(counters) is list and len(counters)==2 and all(type(v) is int for v in counters)
            and counters[0]>=9463+18*ROLES.index(role) and counters[1]>=11091,'counter floor')
    expected = dict(decision='GO',role=role,round='S501',calls=18,attempt=num,counters=counters,
                    proof_sha256=proof,queue_sha256=agreement,cutoff='2021-12-30',
                    out='data/run/strategy40/S5/'+name)
    require(expected==result and type(result['calls']) is int,'no grant')
    return result


class Grant:
    def __init__(self,role,num,proof):
        require(proof.parent==HERE/'candidate' and re.fullmatch('check[0-9]{2}[.]jsonl',proof.name),'CHECK')
        self.role,self.num,self.proof = role,num,proof
        self.name = target(role,num)+'.json'
        raw = checked_bytes(CONTROL/self.name)
        self.sha = digest(raw)
        self.proof_sha = digest(checked_bytes(proof))
        self.release = digest(checked_bytes(CONTROL/ACT))
        self.row = authorize(raw,role,num,self.proof_sha,self.release)
        self.root = PROJECT/self.row['out']
        self.gate()

    def gate(self):
        require(self.root.resolve()==self.root and self.root.parent==TEMP,'target path')
        pinned(CONTROL,ACT,self.release)
        pinned(self.proof.parent,self.proof.name,self.proof_sha)
        raw = pinned(CONTROL,self.name,self.sha)
        require(authorize(raw,self.role,self.num,self.proof_sha,self.release)==self.row,'grant changed')

    def evidence(self):
        return dict(grant=self.row,sha=self.sha,pins=dict(pins1734=pins1734(),pins118=list(PINS[self.role])))

    def inputs(self,session):
        self.gate()
        require(session.b.root==self.root/self.role and session.meta['proof']==self.evidence()
                and session.mode=='R' and session.role==self.role and not session.starts and not session.bound,
                'input identity')
        session.guard()
        boot = parse_entry(checked_bytes(session.boot))
        require(boot['attempt_id']=='BOOT' and boot['role']==self.role and boot['status']=='START' and
                boot['run_id']==session.uid and boot['provenance_sha256']==session.h,'boot')
        return (DIAP/'moex_discovery/data/final_v6/candles_10m/stocks',
                DIAP/'data/run/diap_s5_1734_R_independent_01',
                DIAP/'data/run'/f'diap_c118_{self.role}_01'/'selected')


def receipt(grant):
    grant.gate()
    rows = list(map(parse_entry,checked_bytes(grant.root/'run.jsonl').splitlines()))
    require([e['status'] for e in rows]==['START','BOOT']+['CALL']*18+['PUBLISHED','SUCCESS']
            and rows[0]['proof']==grant.proof_sha and rows[0]['grant']==grant.sha and
            all(e['role']==grant.role for e in rows) and
            tuple(e['start']['name'] for e in rows[2:-2])==PLANNED,'journal or order')
    folder = grant.root/grant.role
    pub = rows[-2]
    require(pub['files']==inventory(folder) and pub['charged']<GIB and pub['proof']==grant.evidence()
            and rows[1]['boot']==digest(checked_bytes(folder/'boot.jsonl').splitlines()[0]+b'\n')
            and sum(p.endswith('.parquet') for p in pub['files'])==203,'publication')
    return rows


def predecessor(grant):
    if grant.role=='independent':
        first = Grant('author',grant.num,grant.proof)
        receipt(first)
        a,b = first.row['counters']
        require(grant.row['counters']==[a+18,b],'START counters')
    else:
        require(not os.path.lexists(TEMP/target('independent',grant.num)),'other role started')


def run(grant):
    from candidate.check import verify,current
    require(not os.path.lexists(grant.root),'output reuse')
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
        budget = Budget(folder,limit=GIB,reserve=GIB,pending=GIB if role=='author' else 0)
        proof = grant.evidence()
        session = Books(budget,role,'R',proof)
        try:
            emit(log,'BOOT',role=role,run_id=session.uid,boot=digest(checked_bytes(session.boot)))
            dispatch(session,grant.inputs(session),proof,gate,log)
            gate()
            files = inventory(folder)
            require(sum(k.endswith('.parquet') for k in files)==203,'files')
            budget.check()
            emit(log,'PUBLISHED',role=role,proof=proof,files=files,charged=budget.charged,
                 logical=budget.logical,observed=budget.observed)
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
    from candidate.check import verify,current
    grants = [Grant(role,num,proof) for role in ROLES]
    predecessor(grants[1])
    before = verify(proof)
    journals = [receipt(g) for g in grants]
    log = TEMP/('S501_pair_'+num+'.jsonl')
    require(not os.path.lexists(log),'prior comparison')
    emit(log,'START',calls=0,proof=grants[0].proof_sha,grants=[g.sha for g in grants])
    try:
        hashes,readers,inputs = {},[],[]
        for grant,rows in zip(grants,journals):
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
    path = HERE/'candidate'/proof
    if role=='pair':
        pair(num,path)
    else:
        run(Grant(role,num,path))
