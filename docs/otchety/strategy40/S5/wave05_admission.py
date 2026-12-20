"""One externally approved CTRL and REF role. No historical read during imports or CHECK."""
import os
import re
import signal
import sys
import traceback

from r05_adapter import DIAP, HERE, PROJECT, require
from r05_check import pins1734
from r05_projection import pinned
from wave05_run import run_role, inventory, emit, ROLES, TEMP
from wave05_review import compare
from wave05_store import (PLAN, GIB, checked_bytes, digest, directory_sync, parse_entry)
from c124_reference import PINS
from c110_stage import control_descriptors

CONTROL = HERE.parent
RELEASE = 'S5_RELEASE.md'


def scope(role, version):
    require(role in ROLES and re.fullmatch('[0-9]{2}',version) and version!='00', 'role or version')
    return 'S5CTRL_'+role+'_'+version


def decision(raw, role, version, proof_pin, release_pin):
    name = scope(role,version)
    require(all(re.fullmatch('[0-9a-f]{64}',v) for v in (proof_pin,release_pin)),'proof PIN')
    row = parse_entry(raw)
    expected = dict(decision='GO',round='S5CTRL',role=role,attempt=version,
                    proof_sha256=proof_pin,out='data/run/strategy40/S5/'+name,
                    calls=2,cutoff='2021-12-30',queue_sha256=release_pin)
    counts = row.get('counters')
    require(type(counts) is list and len(counts)==2 and all(type(n) is int for n in counts)
            and counts[0]>=9459+2*ROLES.index(role) and counts[1]>=11091, 'counter floor')
    require(row==dict(expected,counters=counts) and type(row['calls']) is int,'not authorized')
    return row


class Grant:
    def __init__(self,role,version,proof):
        name = scope(role,version)
        require(proof.parent==HERE and re.fullmatch('check05_[0-9]{2}[.]jsonl',proof.name),'CHECK path')
        self.role,self.version,self.proof = role,version,proof
        self.name = name+'.json'
        approval = checked_bytes(CONTROL/self.name)
        self.sha = digest(approval)
        self.proof_sha = digest(checked_bytes(proof))
        self.release = digest(checked_bytes(CONTROL/RELEASE))
        self.record = decision(approval,role,version,self.proof_sha,self.release)
        self.root = PROJECT/self.record['out']
        require(self.root.parent==TEMP and self.root.resolve()==self.root, 'out')
        self.gate()

    def gate(self):
        pinned(CONTROL, RELEASE,self.release)
        pinned(HERE,self.proof.name,self.proof_sha)
        raw = pinned(CONTROL,self.name,self.sha)
        require(decision(raw,self.role,self.version,self.proof_sha,self.release)==self.record,'grant drift')

    def evidence(self):
        return dict(approval=self.record, approval_sha=self.sha, aux=pins1734(), reference=list(PINS[self.role]))

    def inputs(self,session):
        self.gate()
        require(session.mode=='R' and session.role==self.role and not session.starts and
                session.b.root==self.root/self.role and session.meta['proof']==self.evidence()
                and not session.closed and not session.failed,'unapproved role')
        session.guard()
        boot = parse_entry(checked_bytes(session.boot))
        require(boot['status']=='START' and boot['role']==self.role and boot['attempt_id']=='BOOT'
                and boot['run_id']==session.uid and boot['provenance_sha256']==session.h,'no BOOT')
        # First use of the R-only control register is inside the durable BOOT.
        controls = control_descriptors()
        self.gate()
        return (DIAP/'moex_discovery/data/final_v6/candles_10m/stocks',
                DIAP/'data/run/diap_s5_1734_R_independent_01',
                DIAP/'data/run'/f'diap_c118_{self.role}_01'/'selected',
                dict(pins1734=pins1734(),pins118=PINS[self.role]),controls)


def receipt(grant):
    grant.gate()
    rows = list(map(parse_entry,checked_bytes(grant.root/'run.jsonl').splitlines()))
    require([r['status'] for r in rows]==['START','BOOT','CALL','CALL','PUBLISHED','SUCCESS']
            and rows[0]['grant']==grant.sha and rows[0]['proof']==grant.proof_sha
            and rows[0]['role']==grant.role and rows[1]['role']==grant.role and
            [r['start']['name'] for r in rows[2:4]]==list(PLAN), 'incomplete prior role')
    pub = rows[4]
    meta = pub['meta']
    require(pub['role']==meta['role']==grant.role and meta['proof']==grant.evidence()
            and meta['mode']=='R' and meta['synthetic'] is False
            and pub['files']==inventory(grant.root/grant.role) and pub['charged']<GIB
            and pub['summary']['attempts']==2 and pub['summary']['saved_money_views']==5
            and pub['summary']['status']=='PASS','publication changed')
    return meta


def predecessor(grant):
    if grant.role=='independent':
        first = Grant('author',grant.version,grant.proof)
        receipt(first)
        a,b = first.record['counters']
        require(grant.record['counters']==[a+2,b], 'prior START accounting')
    else:
        require(not os.path.lexists(TEMP/scope('independent',grant.version)),'role order')


def role_run(grant):
    from wave05_check import verify_proof, current
    require(not os.path.lexists(grant.root),'output reuse')
    predecessor(grant)
    freeze = verify_proof(grant.proof)
    grant.gate()
    grant.root.mkdir()
    directory_sync(TEMP)
    log = grant.root/'run.jsonl'
    emit(log,'START',role=grant.role,proof=grant.proof_sha,grant=grant.sha)
    try:
        def gate():
            grant.gate()
            require(current()==freeze,'source drift')
        run_role(grant.root/grant.role,'R',grant.role,grant.evidence(),gate,grant.inputs,log)
        gate()
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'ERROR',
             reason=repr(exc),trace=traceback.format_exc()[-1200:])
        raise
    emit(log,'SUCCESS',role=grant.role)
    receipt(grant)


def review_pair(version, proof):
    from wave05_check import verify_proof, current
    grants = [Grant(role,version,proof) for role in ROLES]
    predecessor(grants[1])
    before = verify_proof(proof)
    metadata = [receipt(g) for g in grants]
    folders = [g.root/g.role for g in grants]
    old = [DIAP/'data/run'/f'diap_c118_{g.role}_01'/'selected' for g in grants]
    log = TEMP/('pair05_'+version+'.jsonl')
    require(not os.path.lexists(log), 'review already exists')
    emit(log,'START',calls=0,proof=grants[0].proof_sha,grants=[g.sha for g in grants])
    try:
        result = compare(folders,metadata,old,[None,None])
        require([receipt(g) for g in grants]==metadata and current()==before, 'source drift')
    except BaseException as exc:
        emit(log,'INTERRUPTED' if isinstance(exc,KeyboardInterrupt) else 'ERROR',reason=repr(exc))
        raise
    emit(log,'SUCCESS',calls=0,result=result)


if __name__ == '__main__':
    os.environ['NUMBA_CACHE_DIR'] = str(TEMP/'numba')
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    role,version,proof = sys.argv[1:]
    require(re.fullmatch('check05_[0-9]{2}[.]jsonl',proof),'proof filename')
    if role=='pair':
        review_pair(version,HERE/proof)
    else:
        role_run(Grant(role,version,HERE/proof))
