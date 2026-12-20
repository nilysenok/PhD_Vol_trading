"""Verify S6-07 metadata and D-199 receipts. Never run or authorize a strategy."""
import csv
import json
import re
import sys

from audit_c131 import HERE, BASE, demand, lines, read, unique
from audit_s606_run import PRIOR as STAMP, baseline as start
from audit_s601_run import ROLES, digest
from audit_s607 import KEYS

PRIOR = '51a2193543e01a2a39e7126892995b17299f7c72adf3b9989a66fcf511b3c1df'
CHECK = 'ff2cb9e933b46cf95e9d3bc697df7220cd772dea1e7a6f7800b0b7c4e471d122'
PROOF = HERE / 'S6/trajectory/check_s607_01.jsonl'


def verified_entries(folder, role, kind, grant, pin, seen, *, wave="S607"):
    demand(wave=='S607','unknown wave')
    version,order,files = 'S6-07:v1', ['S6-07:'+k for k in KEYS], 613
    count = len(order)
    demand(folder.parent==BASE and role in ROLES and grant['role']==role,'location')
    demand(kind in ('cash','positive','R') and grant['synthetic'] is (kind!='R'),'domain')
    if kind=='R':
        demand(re.fullmatch(wave+'_'+role+'_[0-9]{2}',folder.name),'R location')
    else:
        demand(re.fullmatch(wave+'_test_'+kind+'_[0-9]{2}_'+role,folder.name),'fixture location')
    demand({p.name for p in folder.iterdir()}=={'run.jsonl',role},'wave')
    log = lines(read(folder/'run.jsonl',pin))
    demand([r['event'] for r in log]==['START','BOOT']+['CALL']*count+['PUBLISHED','SUCCESS']
           and all(r['role']==role for r in log),'sequence')
    demand(log[0]['grant']==grant and log[0]['kind']==kind,'grant')
    root = folder/role
    p = log[-2]
    inv = p['inventory']
    paths = list(root.rglob('*'))
    historical = 3*2**30
    demand(0<p['charged']<=(historical if kind=='R' else 2**28),'charge')
    demand(len(inv)==files and not any(x.is_symlink() for x in paths)
           and set(inv)=={x.relative_to(root).as_posix() for x in paths if x.is_file()},'inventory')
    demand(sum(k.endswith('.parquet') for k in inv)==548 and
           {k for k in inv if k.startswith('review/') and k.endswith('.parquet')}==
           {'review/'+k+'.parquet' for k in ('charges','support','rights','ranks','holds','panels')},
           'review coverage')
    demand(p['charged']>=p['observed']>=0 and p['logical']==sum((root/k).stat().st_size for k in inv),
           'accounting')
    for key,h in inv.items():
        demand(re.fullmatch('[a-f0-9]{64}',h),'file hash')
        read(root/key,h)
    demand(inv['selected/inputs.json']==p['bound'] and inv['review/SUCCESS.json']==p['review'],'binding')
    def item(key):
        return read(root/key,inv[key])
    boot = item('boot.jsonl')
    run = log[1]['run']
    demand(digest(boot.splitlines(keepends=True)[0])==log[1]['digest'],'boot hash')
    demand([x['status'] for x in lines(boot)]==['START','SUCCESS'],'boot')
    prov = json.loads(item('selected/provenance.json'),object_pairs_hook=unique)
    scope = prov['provenance']
    demand(prov['run_id']==run and scope['authority']==grant and scope['kind']==kind
           and scope['role']==role and scope['ids']==order and scope['version']==version
           and scope['synthetic'] is grant['synthetic'],'provenance')
    raw = item('selected/lifecycle.jsonl')
    journal = lines(raw)
    demand([v['status'] for v in journal]==['RUN_START']+['START','SUCCESS']*count+['RUN_SUCCESS'],'events')
    demand(all(v['role']==role and v['run_id']==run and v['provenance_sha256']==prov['provenance_sha256']
               for v in journal+lines(boot)),'ids')
    ends = json.loads(item('selected/completion.json'),object_pairs_hook=unique)
    prior = b''.join(raw.splitlines(keepends=True)[:-1])
    demand(len(prior)==ends['lifecycle_prefix_size'] and digest(prior)==ends['lifecycle_prefix_sha256'],
           'completion prefix')
    covered = {k[9:] for k in inv if k.startswith('selected/')}
    demand(len(ends['attempts'])==count and len(ends['inventory'])==files-16 and
           all(inv['selected/'+k]==v for k,v in ends['inventory'].items()) and
           covered==set(ends['inventory'])|{'lifecycle.jsonl','completion.json'},'completion')
    registry = item('attempts.csv').splitlines(keepends=True)
    records = list(csv.reader(s.decode() for s in registry))
    demand(len(records)==count+1,'number of calls')
    ids = []
    for i,name in enumerate(order,1):
        a,b = journal[2*i-1:2*i+1]
        entry = log[1+i]
        demand(entry['start']==a and a['name']==name and a['strategy']=='S6' and a['inputs']==p['bound'],
               'START')
        demand(all(a[k]==b[k] for k in ('attempt_id','inputs','name','strategy')),'terminal')
        token = a['attempt_id']
        demand(re.fullmatch('[a-f0-9]{32}',token) and token not in seen,'attempt')
        seen.add(token)
        ids.append(token)
        path = 'selected/id_'+name.encode().hex()+'_'+token+'/'
        demand(lines(item(path+'START.json'))==[a] and 'selected/'+b['manifest']==path+'manifest.json'
               and b['manifest_sha256']==inv[path+'manifest.json'],'binding')
        demand(ends['attempts'][token]==dict(name=name,strategy='S6',terminal='SUCCESS'),'terminal status')
        label = f"{name}; START; {version} {kind}; attempt_id={token}; run_id={run}; " \
                f"provenance_sha256={a['provenance_sha256']}; inputs={p['bound']}"
        demand(records[i]==[str(i),label]+['']*6 and digest(b''.join(registry[:i+1]))==entry['registry'],
               'CSV prefix')
    return dict(role=role,run=run,ids=ids,registry=inv['attempts.csv'],lifecycle=digest(raw),
                files=len(inv),receipt=pin,charged=p['charged'])


def baseline():
    act = json.loads(read(HERE/'S606_COUNT_01.json',PRIOR),object_pairs_hook=unique)
    counters,ids = start()
    demand(act['event']=='PASS' and act['previous']==STAMP and len(act['publications'])==2,'prior')
    for role,row in zip(ROLES,act['publications']):
        demand((row['strategy'],row['role'],len(row['ids']))==('S6',role,26),'prior order')
        size = len(ids)
        ids.update(row['ids'])
        demand(len(ids)==size+26,'duplicate prior ID')
        counters['S6'] += 26
    demand(counters==act['current']==dict(S5=9743,S6=11287) and sum(counters.values())==act['N']==21030,
           'prior counters')
    demand(len(ids)==496,'total held start records')
    return counters,ids


def fixtures():
    proof = lines(read(PROOF,CHECK))
    demand(proof[-1]['event']=='PASS' and proof[0]['history']==0,'synthetic proof')
    demand([r['event'] for r in proof]==['START']+5*['TESTS']+2*['PAIR']+['PASS'],'proof')
    demand(all(r['exit']==0 and digest(r['log'].encode())==r['sha'] for r in proof[1:6])
           and '502 passed' in proof[1]['log'],'tests')
    _,seen = baseline()
    count = len(seen)
    for kind,step in zip(('cash','positive'),proof[-3:-1]):
        path = BASE/f'S607_test_{kind}_01.jsonl'
        log = lines(read(path,step['sha']))
        demand(step['kind']==kind==log[0]['kind'] and log[0]['context']==proof[-1]['context']
               and log[-1]['event']=='PASS' and log[-2]['calls']==0,'trial')
        demand([r['event'] for r in log]==['START','ROLE','SEALED','ROLE','SEALED',
               'VERIFIED','VERIFIED','REFERENCE','REFERENCE','MATCH','PASS'],'check sequence')
        before=seen.copy()
        for i,role in enumerate(ROLES):
            folder = BASE/(path.stem+'_'+role)
            grant = dict(role=role,kind=kind,synthetic=True,context=log[0]['context'])
            entry = log[2+2*i]
            row = verified_entries(folder,role,kind,grant,entry['pin'],seen,wave='S607')
            demand(entry['count']==len(row['ids'])==26 and row['charged']==log[5+i]['charged']
                   and row['files']==entry['files']==613,'trial records')
            demand(log[5+i]['pin']==entry['pin'] and log[5+i]['files']==entry['files']
                   and log[5+i]['role']==role==entry['role'],'verified identity')
            original=log[7+i]
            demand(original['role']==role and original['tables']==13 and len(original['witness'])==17
                   and original['synthetic_originals'] and original['max_abs']==0 and
                   original['orders']==original['filled']==(238 if kind=='positive' else 0),'reference')
        demand(sorted(seen-before)==step['ids'],'ID receipt')
        report = log[-2]['report']
        demand(report==step['report'] and (report['views'],report['tables'],report['positions'])==(29,538,493)
               and 0<=report['max_abs']<2e-12,'comparison')
        positive = kind=='positive'
        demand(len(report['long'])==25 and report['trades']['REF']==(238 if positive else 0)
               and set(report['trades'])==set(report['long']) and step['files']==1226
               and step['starts']==52 and report['rows']==(4553546 if positive else 4515577),
               'artificial coverage')
        demand(sum(report['long'].values())==(1326 if positive else 0)
               and sum(report['trades'].values())==(3094 if positive else 0)
               and all(0<=days<=report['trades'][k] for k,days in report['long'].items())
               and report['long']['REF']==(102 if positive else 0),'artificial gaps')
        decision = log[-2]['decision']
        demand(set(decision)==set('ABC') and report['opportunities']==31042 and
               report['insufficient']==sum(len(r['insufficient']) for r in decision.values())==242
               and all(report[k]==dict(absent=24,empty=516,unstable=0) for k in ('move','net')),'scope')
        for k,r in decision.items():
            demand(len(r['money'])==dict(A=78,B=62,C=62)[k] and set(r['books'])=={k,'E_'+k}
                   and all((len(v['primary']),len(v['target']))==(5,4) for v in r['books'].values()),
                   'decision layout')
        for k,n in report['trades'].items():
            active=positive and (k=='REF' or k.startswith('E_'))
            demand(n==(238 if active else 0) and report['long'][k]==(102 if active else 0),'books')
    demand(len(seen)==count+104,'trial ids')
    return dict(calls=len(seen)-count,files=sum(s['files'] for s in proof[-3:-1]),history=0)


def run(trial):
    from datetime import datetime, timezone
    import os
    demand(re.fullmatch('[0-9]{2}',trial),'scope')
    with (HERE/f's607_check_{trial}.jsonl').open('x') as out:
        def entry(event,**items):
            print(json.dumps(dict(event=event,calls_R=0,utc=datetime.now(timezone.utc).isoformat(),
                                  **items),sort_keys=True),file=out,flush=True)
            os.fsync(out.fileno())
        entry('START',inputs=[CHECK,PRIOR],code=digest(read(HERE/'audit_s607_check.py')))
        try:
            result=fixtures()
        except BaseException as e:
            entry('STOP',error=repr(e)[:160])
            raise
        entry('PASS',**result)


if __name__=='__main__':
    run(sys.argv[1])
