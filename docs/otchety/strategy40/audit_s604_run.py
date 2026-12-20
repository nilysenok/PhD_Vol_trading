"""Verify S6-04 metadata and D-199 receipts. Never run or authorize a strategy."""
import json
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read, unique
from audit_s504_run import STAMP, start
from audit_s601_run import ROLES, digest, verified_entries

PRIOR = '47f50990fd16c26dc6316a0f3dd4d3126274e4d9d2b18f95e2f930972dfbaa7e'
CHECK = 'ae3edd09b57daf88036933186e02d569014a8b8dde34de6998a7824f0f04f581'
PROOF = HERE / 'S6/rotation/check_s604_01.jsonl'


def baseline():
    act = json.loads(read(HERE/'S504_COUNT_01.json',PRIOR),object_pairs_hook=unique)
    counters,ids = start()
    demand(act['event']=='PASS' and act['previous']==STAMP and len(act['publications'])==2,'prior')
    for role,row in zip(ROLES,act['publications']):
        demand((row['strategy'],row['role'],len(row['ids']))==('S5',role,26),'prior order')
        size = len(ids)
        ids.update(row['ids'])
        demand(len(ids)==size+26,'duplicate prior ID')
        counters['S5'] += 26
    demand(counters==act['current']==dict(S5=9639,S6=11157) and sum(counters.values())==act['N']==20796,
           'prior counters')
    demand(len(ids)==262,'total held start records')
    return counters,ids


def fixtures():
    proof = lines(read(PROOF,CHECK))
    demand(proof[-1]['event']=='PASS' and proof[0]['history']==0,'synthetic proof')
    _,seen = baseline()
    count = len(seen)
    for kind,step in zip(('cash','positive'),proof[-3:-1]):
        path = BASE/f'S604_test_{kind}_01.jsonl'
        log = lines(read(path,step['sha']))
        demand(step['kind']==kind==log[0]['kind'] and log[0]['context']==proof[-1]['context']
               and log[-1]['event']=='PASS' and log[-2]['calls']==0,'trial')
        demand([r['event'] for r in log]==['START','ROLE','SEALED','ROLE','SEALED',
               'VERIFIED','VERIFIED','REFERENCE','REFERENCE','MATCH','PASS'],'check sequence')
        for i,role in enumerate(ROLES):
            folder = BASE/(path.stem+'_'+role)
            grant = dict(role=role,kind=kind,synthetic=True,context=log[0]['context'])
            entry = log[2+2*i]
            row = verified_entries(folder,role,kind,grant,entry['pin'],seen,wave='S604')
            demand(entry['count']==len(row['ids'])==20 and row['charged']==log[5+i]['charged']
                   and row['files']==entry['files']==486,'trial records')
            demand(log[5+i]['pin']==entry['pin'] and log[5+i]['files']==entry['files']
                   and log[5+i]['role']==role==entry['role'],'verified identity')
            original=log[7+i]
            demand(original['role']==role and original['tables']==13 and len(original['witness'])==17
                   and original['synthetic_originals'] and original['max_abs']==0 and
                   original['orders']==original['filled']==(238 if kind=='positive' else 0),'reference')
        report = log[-2]['report']
        demand(report==step['report'] and (report['views'],report['tables'],report['positions'])==(23,423,391)
               and 0<=report['max_abs']<2e-12,'comparison')
        for k,days in report['long'].items():
            active = kind=='positive' and k.startswith('E_')
            demand(days==(102 if active else 0) and report['trades'][k]==(238 if active else 0),
                   'artificial delay counts')
        demand(len(report['long'])==18 and report['trades']['REF']==(238 if kind=='positive' else 0)
               and step['files']==972,'artificial coverage')
    demand(len(seen)==count+80,'trial ids')
    return dict(calls=len(seen)-count,files=sum(s['files'] for s in proof[-3:-1]),history=0)


def validate(grant,role,act,counters,previous):
    demand(role in ROLES and ((previous is None)==(role=='author')),'role order')
    demand(counters==dict(S5=9639,S6=11157+20*ROLES.index(role)),'counter drift')
    if previous is not None:
        demand(re.fullmatch('[a-f0-9]{64}',previous),'invalid predecessor')
    expected = dict(role=role,decision='GO',attempt='01',round='S6-04:v1',calls=20,cutoff='2021-12-30',
                    limit=2**31,reserve=2**31,proof_sha256=CHECK,release_sha256=digest(act),
                    author_run_sha256=previous,before=dict(counters,N=sum(counters.values())),
                    out=f'data/run/strategy40/S6/S604_{role}_01')
    demand(json.dumps(grant,sort_keys=True)==json.dumps(expected,sort_keys=True),'grant mismatch')


def release(act):
    demand(re.findall(rb'^S5=.*$',act,re.M)==[b'S5=9639 S6=11157 N=20796'],'release')
    count = b'COUNT=S504_COUNT_01.json SHA256='+PRIOR.encode()
    demand(re.findall(rb'^COUNT=.*$',act,re.M)==[count],'source of counters')


def walk(pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in pins),'supply author then independent hashes')
    counters,seen = baseline()
    act = read(HERE/'S604_RELEASE.md')
    release(act)
    demand(lines(read(PROOF,CHECK))[-1]['event']=='PASS','proof')
    rows = []
    for role,pin in zip(ROLES,pins):
        raw = read(HERE/f'S604_{role}_01.json')
        spec = json.loads(raw,object_pairs_hook=unique)
        validate(spec,role,act,counters,pins[0] if rows else None)
        auth = dict(role=role,approval=spec,go=digest(raw),proof=PROOF.name,synthetic=False)
        row = verified_entries(BASE/f'S604_{role}_01',role,'R',auth,pin,seen,wave='S604')
        demand(len(row['ids'])==20 and all(row['run']!=r['run'] for r in rows),'role identity')
        counters['S6'] += len(row['ids'])
        rows.append(dict(row,grant=digest(raw),proof=CHECK,strategy='S6'))
    return dict(previous=PRIOR,current=counters,N=sum(counters.values()),publications=rows)


if __name__=='__main__':
    result = fixtures() if sys.argv[1:]==['fixtures'] else walk(sys.argv[1:])
    print(json.dumps(result,sort_keys=True,indent=2))
