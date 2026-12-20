"""Verify S6-02 metadata and D-199 receipts. Never run or authorize a strategy."""
import json
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read, unique
from audit_sequence import LAST, initial
from audit_s601_run import ROLES, digest, verified_entries

PRIOR = 'a7e9ae5a86345828e0f9c9f5721fc782fbdef5110370795024e7f9d5e0fb44a7'
CHECK = 'cfe8ebe8757ed4ddae78536d421b490d1df5f5358dbdaf2817890da0c5cee03a'
PROOF = HERE / 'S6/balance/check_s602_01.jsonl'


def baseline():
    act = json.loads(read(HERE/'S501_COUNT_01.json',PRIOR),object_pairs_hook=unique)
    counters,ids = initial()
    demand(act['event']=='PASS' and act['previous']==LAST and len(act['publications'])==4,'prior')
    for row,(name,role,n) in zip(act['publications'],[(s,r,n) for s,n in [('S6',9),('S5',18)]
                                                      for r in ROLES]):
        demand((row['strategy'],row['role'],len(row['ids']))==(name,role,n),'receipt order')
        size = len(ids)
        ids.update(row['ids'])
        demand(len(ids)==size+n,'duplicate prior ID')
        counters[name] += n
    demand(counters==act['current']==dict(S5=9499,S6=11109) and sum(counters.values())==act['N']==20608,
           'D-199 start')
    return counters,ids


def fixtures():
    proof = lines(read(PROOF,CHECK))
    demand(proof[-1]['event']=='PASS' and proof[0]['history']==0,'synthetic proof')
    seen = set()
    for kind,step in zip(('cash','positive'),proof[-3:-1]):
        path = BASE/f'S602_test_{kind}_01.jsonl'
        log = lines(read(path,step['sha']))
        demand(step['kind']==kind==log[0]['kind'] and log[0]['context']==proof[-1]['context']
               and log[-1]['event']=='PASS' and log[-2]['calls']==0,'trial')
        for i,role in enumerate(ROLES):
            folder = BASE/(path.stem+'_'+role)
            grant = dict(role=role,kind=kind,synthetic=True,context=log[0]['context'])
            entry = log[2+2*i]
            row = verified_entries(folder,role,kind,grant,entry['pin'],seen,wave='S602')
            demand(entry['count']==len(row['ids'])==12 and row['charged']==log[5+i]['charged']
                   and row['files']==entry['files']==307,'trial records')
        report = log[-2]['report']
        demand(report==step['report'] and (report['views'],report['tables'],report['positions'])==(15,260,255)
               and 0<=report['max_abs']<2e-12,'comparison')
    demand(len(seen)==48,'trial ids')
    return dict(calls=len(seen),files=sum(s['files'] for s in proof[-3:-1]),history=0)


def validate(grant,role,act,counters,previous):
    demand(role in ROLES and ((previous is None)==(role=='author')),'role order')
    demand(counters==dict(S5=9499,S6=11109+12*ROLES.index(role)),'counter drift')
    expected = dict(role=role,decision='GO',attempt='01',round='S6-02:v1',calls=12,cutoff='2021-12-30',
                    limit=2**31,reserve=2**31,proof_sha256=CHECK,release_sha256=digest(act),
                    author_run_sha256=previous,before=dict(counters,N=sum(counters.values())),
                    out=f'data/run/strategy40/S6/S602_{role}_01')
    demand(json.dumps(grant,sort_keys=True)==json.dumps(expected,sort_keys=True),'grant mismatch')


def walk(pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in pins),'supply author then independent hashes')
    counters,seen = baseline()
    act = read(HERE/'S602_RELEASE.md')
    demand(re.findall(rb'^S5=.*$',act,re.M)==[b'S5=9499 S6=11109 N=20608'],'release')
    demand(lines(read(PROOF,CHECK))[-1]['event']=='PASS','proof')
    rows = []
    for role,pin in zip(ROLES,pins):
        raw = read(HERE/f'S602_{role}_01.json')
        spec = json.loads(raw,object_pairs_hook=unique)
        validate(spec,role,act,counters,pins[0] if rows else None)
        auth = dict(role=role,approval=spec,go=digest(raw),proof=PROOF.name,synthetic=False)
        row = verified_entries(BASE/f'S602_{role}_01',role,'R',auth,pin,seen,wave='S602')
        demand(len(row['ids'])==12 and all(row['run']!=r['run'] for r in rows),'role identity')
        counters['S6'] += len(row['ids'])
        rows.append(dict(row,grant=digest(raw),proof=CHECK,strategy='S6'))
    return dict(previous=PRIOR,current=counters,N=sum(counters.values()),publications=rows)


if __name__=='__main__':
    result = fixtures() if sys.argv[1:]==['fixtures'] else walk(sys.argv[1:])
    print(json.dumps(result,sort_keys=True,indent=2))
