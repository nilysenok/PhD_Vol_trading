"""Внешний счётчик С6-07. Только после регистрации соответствующей роли."""
import json
import re
import sys
from audit_s607_check import (HERE, BASE, PROOF, CHECK, ROLES, read, digest, demand, lines, unique,
                              verified_entries, baseline as start, PRIOR as STAMP)

PRIOR='0807ecc8ad3fb24d7a6944c03e4e929a95398d44563351efd5a29f7f7ee8f005'
S5_PROOF='e8ddbfb9ce531502ec62de348f98395a052741fa8e903e7f5f1717e20d43996c'
RECEIPTS=['7790a788a5e70aea92287def387e73d922620d6b651530ddc655b29f1d097bad',
          'd6caeb7c763d74c93731944bcfae57283f549cf51362cd60018969eff9f79523']


def advance(act,counters,ids):
    demand(act['event']=='PASS' and act['previous']==STAMP and len(act['publications'])==2,'source')
    for role,receipt,row in zip(ROLES,RECEIPTS,act['publications']):
        demand((row['strategy'],row['role'],len(row['ids']),row['proof'],row['files'],row['receipt'])==
               ('S5',role,26,S5_PROOF,348,receipt),'prior publication')
        n=len(ids)
        ids.update(row['ids'])
        demand(len(ids)==n+26 and all(re.fullmatch('[a-f0-9]{32}',x) for x in row['ids']),'ID')
        counters['S5']+=26
    demand(counters==act['current']==dict(S5=9795,S6=11287) and sum(counters.values())==act['N']==21082
           and len(ids)==548,'base count')
    return counters,ids


def baseline():
    previous=json.loads(read(HERE/'S507_COUNT_01.json',PRIOR),object_pairs_hook=unique)
    return advance(previous,*start())


def validate(grant,role,act,counters,previous):
    demand(role in ROLES and ((previous is None)==(role=='author')),'role order')
    demand(counters==dict(S5=9795,S6=11287+26*ROLES.index(role)),'counter drift')
    if previous is not None:
        demand(re.fullmatch('[a-f0-9]{64}',previous),'invalid predecessor')
    expected = dict(role=role,decision='GO',attempt='01',round='S6-07:v1',calls=26,cutoff='2021-12-30',
                    limit=3*2**30,reserve=3*2**30,proof_sha256=CHECK,release_sha256=digest(act),
                    author_run_sha256=previous,before=dict(counters,N=sum(counters.values())),
                    out=f'data/run/strategy40/S6/S607_{role}_01')
    demand(json.dumps(grant,sort_keys=True)==json.dumps(expected,sort_keys=True),'grant mismatch')


def release(act):
    demand(len(act.splitlines())==2,'release format')
    demand(act.splitlines()[0]==b'S5=9795 S6=11287 N=21082','release')
    count = b'COUNT=S507_COUNT_01.json SHA256='+PRIOR.encode()
    demand(re.findall(rb'^COUNT=.*$',act,re.M)==[count],'source of counters')


def walk(pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in pins),'supply author then independent hashes')
    counters,seen = baseline()
    act = read(HERE/'S607_RELEASE.md')
    release(act)
    demand(lines(read(PROOF,CHECK))[-1]['event']=='PASS','proof')
    rows = []
    for role,pin in zip(ROLES,pins):
        raw = read(HERE/f'S607_{role}_01.json')
        spec = json.loads(raw,object_pairs_hook=unique)
        validate(spec,role,act,counters,pins[0] if rows else None)
        auth = dict(role=role,approval=spec,go=digest(raw),proof=PROOF.name,synthetic=False)
        row = verified_entries(BASE/f'S607_{role}_01',role,'R',auth,pin,seen,wave='S607')
        demand(len(row['ids'])==26 and all(row['run']!=r['run'] for r in rows),'role identity')
        counters['S6'] += len(row['ids'])
        rows.append(dict(row,grant=digest(raw),proof=CHECK,strategy='S6'))
    return dict(previous=PRIOR,current=counters,N=sum(counters.values()),publications=rows)


if __name__=='__main__':
    result = walk(sys.argv[1:])
    print(json.dumps(result,sort_keys=True,indent=2))
