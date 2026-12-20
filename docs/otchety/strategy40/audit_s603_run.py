"""Verify S6-03 metadata and D-199 receipts. Never run or authorize a strategy."""
import json
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read, unique
from audit_s502_run import STAMP, start
from audit_s601_run import ROLES, digest, verified_entries

PRIOR = '0a5982aada72482d7b3756f9463c37a569ce55ee015c076cf03711bc6c5f8d0d'
CHECK = 'c0cd1b3cb97367472dfdc2d167852784ffefdb7e5921a30aacd51fa28351f80a'
PROOF = HERE / 'S6/bounce/check_s603_01.jsonl'


def baseline():
    act = json.loads(read(HERE/'S502_COUNT_01.json',PRIOR),object_pairs_hook=unique)
    counters,ids = start()
    demand(act['event']=='PASS' and act['previous']==STAMP and len(act['publications'])==2,'prior')
    for role,row in zip(ROLES,act['publications']):
        demand((row['strategy'],row['role'],len(row['ids']))==('S5',role,20),'prior order')
        size = len(ids)
        ids.update(row['ids'])
        demand(len(ids)==size+20,'duplicate prior ID')
        counters['S5'] += 20
    demand(counters==act['current']==dict(S5=9539,S6=11133) and sum(counters.values())==act['N']==20672,
           'prior counters')
    return counters,ids


def fixtures():
    proof = lines(read(PROOF,CHECK))
    demand(proof[-1]['event']=='PASS' and proof[0]['history']==0,'synthetic proof')
    seen = set()
    for kind,step in zip(('cash','positive'),proof[-3:-1]):
        path = BASE/f'S603_test_{kind}_01.jsonl'
        log = lines(read(path,step['sha']))
        demand(step['kind']==kind==log[0]['kind'] and log[0]['context']==proof[-1]['context']
               and log[-1]['event']=='PASS' and log[-2]['calls']==0,'trial')
        for i,role in enumerate(ROLES):
            folder = BASE/(path.stem+'_'+role)
            grant = dict(role=role,kind=kind,synthetic=True,context=log[0]['context'])
            entry = log[2+2*i]
            row = verified_entries(folder,role,kind,grant,entry['pin'],seen,wave='S603')
            demand(entry['count']==len(row['ids'])==12 and row['charged']==log[5+i]['charged']
                   and row['files']==entry['files']==307,'trial records')
            original=log[7+i]
            demand(original['role']==role and original['tables']==13 and len(original['witness'])==17
                   and original['synthetic_originals'] and original['max_abs']==0 and
                   original['orders']==original['filled']==(238 if kind=='positive' else 0),'reference')
        report = log[-2]['report']
        demand(report==step['report'] and (report['views'],report['tables'],report['positions'])==(15,260,255)
               and 0<=report['max_abs']<2e-12,'comparison')
    demand(len(seen)==48,'trial ids')
    return dict(calls=len(seen),files=sum(s['files'] for s in proof[-3:-1]),history=0)


def validate(grant,role,act,counters,previous):
    demand(role in ROLES and ((previous is None)==(role=='author')),'role order')
    demand(counters==dict(S5=9539,S6=11133+12*ROLES.index(role)),'counter drift')
    expected = dict(role=role,decision='GO',attempt='01',round='S6-03:v1',calls=12,cutoff='2021-12-30',
                    limit=2**31,reserve=2**31,proof_sha256=CHECK,release_sha256=digest(act),
                    author_run_sha256=previous,before=dict(counters,N=sum(counters.values())),
                    out=f'data/run/strategy40/S6/S603_{role}_01')
    demand(json.dumps(grant,sort_keys=True)==json.dumps(expected,sort_keys=True),'grant mismatch')


def walk(pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in pins),'supply author then independent hashes')
    counters,seen = baseline()
    act = read(HERE/'S603_RELEASE.md')
    demand(re.findall(rb'^S5=.*$',act,re.M)==[b'S5=9539 S6=11133 N=20672'],'release')
    demand(lines(read(PROOF,CHECK))[-1]['event']=='PASS','proof')
    rows = []
    for role,pin in zip(ROLES,pins):
        raw = read(HERE/f'S603_{role}_01.json')
        spec = json.loads(raw,object_pairs_hook=unique)
        validate(spec,role,act,counters,pins[0] if rows else None)
        auth = dict(role=role,approval=spec,go=digest(raw),proof=PROOF.name,synthetic=False)
        row = verified_entries(BASE/f'S603_{role}_01',role,'R',auth,pin,seen,wave='S603')
        demand(len(row['ids'])==12 and all(row['run']!=r['run'] for r in rows),'role identity')
        counters['S6'] += len(row['ids'])
        rows.append(dict(row,grant=digest(raw),proof=CHECK,strategy='S6'))
    return dict(previous=PRIOR,current=counters,N=sum(counters.values()),publications=rows)


if __name__=='__main__':
    result = fixtures() if sys.argv[1:]==['fixtures'] else walk(sys.argv[1:])
    print(json.dumps(result,sort_keys=True,indent=2))
