"""Verify the first wave(s) after S5CTRL by receipt only. Never issue grants or run a strategy."""
import json
import re
import sys

from audit_c131 import HERE, lines, read, demand, unique
from audit_s501_run import publication
from audit_s601_run import verified_entries, digest, ROLES

LAST = 'ee5620565b495029fc4e39d7521cdfdd1965ae73266e29c9611f04dd8d00cb62'
ROOT = HERE.parents[2]


def initial():
    act = json.loads(read(HERE/'S5CTRL_COUNT_01.json',LAST),object_pairs_hook=unique)
    prior = lines(read(HERE/'C131_COUNT_02.jsonl',act['previous']))[-1]
    demand(act['event']==prior['event']=='PASS' and act['prior']==prior['current']
           and prior['N']==20550 and act['current']==dict(S5=9463,S6=11091) and act['N']==20554,'counters')
    ids = {x[2] for v in prior['roles'].values() for x in v.get('keys',[])}
    demand(len(ids)==16,'prior')
    for role,receipt in zip(ROLES,act['publications']):
        demand(receipt['role']==role and len(receipt['ids'])==2,'control starts')
        ids.update(receipt['ids'])
    demand(len(ids)==20,'control gap')
    return act['current'].copy(),ids


def validate(spec,name,role,counters,release,proof,previous):
    demand(name in ('S5','S6') and role in ROLES,'scope')
    expected = dict(role=role,decision='GO',attempt='01',cutoff='2021-12-30',
                    proof_sha256=proof,out=f'data/run/strategy40/{name}/{name}01_{role}_01')
    if name=='S6':
        expected.update(round='S6-01:v2',calls=9,before=dict(counters,N=sum(counters.values())),
                        limit=2**31,reserve=2**31,release_sha256=release,author_run_sha256=previous)
    else:
        expected.update(round='S501',calls=18,counters=[counters['S5'],counters['S6']],queue_sha256=release)
    demand(json.dumps(spec,sort_keys=True)==json.dumps(expected,sort_keys=True),'grant mismatch')


def verify(name,role,num,pin,counters,seen,previous):
    demand(name in ('S5','S6') and role in ROLES and re.fullmatch('[0-9]{2}',num)
           and re.fullmatch('[a-f0-9]{64}',pin),'parameters')
    grant = read(HERE/f'{name}01_{role}_01.json')
    spec = json.loads(grant,object_pairs_hook=unique)
    act = read(HERE/f'{name}01_RELEASE.md')
    proof = HERE/name/(f'check_s601_{num}.jsonl' if name=='S6' else f'candidate/check{num}.jsonl')
    report = read(proof)
    end = lines(report)[-1]
    demand(end.get('event',end.get('status'))=='PASS','missing CHECK')
    validate(spec,name,role,counters,digest(act),digest(report),previous)
    out = ROOT/spec['out']
    if name=='S6':
        auth = dict(role=role,approval=spec,go=digest(grant),proof=proof.name,synthetic=False)
        row = verified_entries(out,role,'R',auth,pin,seen)
    else:
        log = lines(read(out/'run.jsonl',pin))
        demand(log[0]['status']=='START' and log[-1]['status']=='SUCCESS'
               and all(e['role']==role for e in log) and log[0]['grant']==digest(grant)
               and log[0]['proof']==digest(report),'grant pin')
        binding = log[-2]['proof']
        demand(binding['grant']==spec and binding['sha']==digest(grant),'binding')
        row = publication(out/role,'R',role,binding,log[1:-1],seen)
        row['receipt'] = pin
    demand(len(row['ids'])==spec['calls'],'incomplete')
    return dict(row,grant=digest(grant),proof=digest(report),strategy=name)


def walk(args):
    counters,ids = initial()
    completed,rows = set(),[]
    demand(len(args)%3==0,'supply strategy, two-digit CHECK and author[,independent] receipts')
    for i in range(0,len(args),3):
        name,num,hashes = args[i:i+3]
        pins = hashes.split(',')
        demand(name not in completed and (len(pins)==2 or (len(pins)==1 and i+3==len(args))),'order')
        completed.add(name)
        for pos,pin in enumerate(pins):
            row = verify(name,ROLES[pos],num,pin,counters,ids,pins[0] if pos else None)
            counters[name] += len(row['ids'])
            rows.append(row)
    return dict(previous=LAST,current=counters,N=sum(counters.values()),publications=rows)


if __name__=='__main__':
    print(json.dumps(walk(sys.argv[1:]),sort_keys=True,indent=2))
