"""Audit S5-06 signed registries. No strategy invocation or decoding of trading tables."""
import csv
import json
import re
import sys

from audit_c131 import HERE, demand, lines, read
from audit_s5ctrl import HEADER
from audit_s505_run import advance, decode, GOALS
from audit_s605_run import baseline, PRIOR
from audit_s506_matrix import (BASE, BOOKS, GIB, MATRIX, PINS, PREFIX, STOP_PIN, ROLES, SOURCE,
                               digest, signature, stopped)

STAMP='c4e287c0fc97997f6783767fa6df2a70b6145aacce6dc17c46b949d6fde29eba'
TRIALS={**PINS,'matrix':MATRIX}
ORDER=['S5-06:'+x for x in BOOKS]
AUX='d6f2695a01c9ad52298620f739152c3dc73fabb09b05aceec80f188f8cb41ae8'
REFERENCE={
    'author':['553cf12a638f733902ec504ddeb24f78c9ac22b370051939c70c4963e5beabef',
              'd0df594aff735bae6d267fb4cf7a07c3e177beef42b80606af0e286fd2be5802'],
    'independent':['f609d01baa8e371a23f10ea6257762427cd401840ef7a86a43b35c8020733dd3',
                   '4ed938f85d41ec038dcc82cfc091fdefdacbb599f930038dc168d9aeeb4c80f3']}


def start():
    counters,ids=baseline()
    advance(counters,ids,decode(read(HERE/'S605_COUNT_01.json',STAMP)),PRIOR,'S6',19)
    demand(counters==dict(S5=9691,S6=11235) and len(ids)==392,'D-199 start')
    return counters,ids


def proof(check):
    rows=lines(read(SOURCE/'check01.jsonl',check))
    demand([r['status'] for r in rows]==['START','TEST','CONTROL','PLACEMENT','PREFIX',
           'PAIR','PAIR','PAIR','PASS'] and all(r['calls_R']==0 for r in rows),'CHECK order')
    start,end=rows[0],rows[-1]
    tests=rows[1]
    demand(tests['test']=='pytest' and tests['exit']==0 and
           digest(tests['output'].encode())==tests['digest'] and
           re.search(r'\b[1-9][0-9]* passed',tests['output']) and 'failed' not in tests['output'],
           'test completion')
    sources=start['sources']
    demand(start['mode']=='SYNTHETIC' and start['version']=='01' and
           end['original_calls']==156 and end['all_ids']==207 and
           set(sources)=={'control','source','files'} and sources['files']['S605_COUNT_01.json']==STAMP
           and signature(sources)==end['source_sha'],'CHECK binding')
    for key,pin in sources['files'].items():
        demand('..' not in key.split('/') and not key.startswith('/'),'source location')
        read(HERE/key,pin)
    demand(rows[4]['item']==dict(sha256=PREFIX,journal=STOP_PIN,stopped=51),'stopped wave')
    placed=rows[3]['item']
    demand(placed['tables']==576 and placed['files']==2088
           and digest(placed['output'].encode())==placed['digest'],'placement')
    for (mode,pin),r in zip(TRIALS.items(),rows[5:8]):
        item=r['item']
        demand((item['name'],item['journal'],item['original'],item['maximum'])==
               (mode,pin,52,0),'trial witness')
        coverage=item['coverage']
        demand(coverage['count']==80 and coverage['omissions']==1640 and
               (coverage['supported'],coverage['enough'])==
               ((80,1640) if mode=='matrix' else (0,0)),'coverage')
    return len(sources['files'])


def folder(mode,role):
    demand(role in ROLES and mode in [*TRIALS,'R'],'scope')
    if mode=='R':
        return BASE/f'S506_{role}_01'/role
    suffix='02' if mode=='matrix' else '01'
    return BASE/f'candidate506_{mode}_{suffix}'/role


def publication(root,mode,proof,events,seen):
    role=root.name
    demand(root==folder(mode,role) and root.resolve()==root,'location')
    demand([r['status'] for r in events]==['BOOT']+['CALL']*26+['PUBLISHED']
           and all(r['role']==role for r in events),'order')
    boot,end = events[0],events[-1]
    uid = boot['run_id']
    demand(uid not in seen and re.fullmatch('[a-f0-9]{32}',uid) and end['proof']==proof,'identity')
    seen.add(uid)
    paths = list(root.rglob('*'))
    pins = end['files']
    demand(not any(p.is_symlink() for p in paths) and len(pins)==348
           and sum(name.endswith('.parquet') for name in pins)==288
           and set(pins)=={p.relative_to(root).as_posix() for p in paths if p.is_file()},'inventory')

    def item(name):
        return read(root/name,pins[name])

    demand(sum(len(item(name)) for name in pins)==end['logical']
           and 0<=end['observed']<=end['charged']<=(GIB if mode=='R' else GIB//2 if mode=='matrix' else GIB//4),'budget')
    provenance = decode(item('selected/provenance.json'))
    meta = provenance['provenance']
    h = digest(json.dumps(meta,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
    demand(h==provenance['provenance_sha256'] and provenance['run_id']==uid
           and meta['target_csv']['sha256']==GOALS and meta['synthetic'] is (mode!='R')
           and meta['role']==role and meta['mode']==mode and meta['round']=='S5-06'
           and meta['ids']==ORDER and meta['proof']==proof,'provenance')
    bootlog = item('boot.jsonl')
    first,last = lines(bootlog)
    raw = item('selected/lifecycle.jsonl')
    journal = lines(raw)
    demand(digest(bootlog.splitlines(keepends=True)[0])==boot['boot'] and first['attempt_id']=='BOOT'
           and first['status']=='START' and last['status']=='SUCCESS'
           and [q['status'] for q in journal]==['RUN_START']+['START','SUCCESS']*26+['RUN_SUCCESS']
           and all(q['role']==role and q['run_id']==uid and q['provenance_sha256']==h
                   for q in [first,*journal,last]),'lifecycle')
    records = item('attempts.csv').splitlines(keepends=True)
    rows = list(csv.reader(row.decode() for row in records))
    demand(rows[0]==HEADER and len(rows)==27,'registry')
    attempts = {}
    for i,name in enumerate(ORDER,1):
        a,b = journal[2*i-1:2*i+1]
        token = a['attempt_id']
        demand(re.fullmatch('[a-f0-9]{32}',token) and token not in seen and events[i]['start']==a,'START')
        seen.add(token)
        demand(a['strategy']=='S5' and a['name']==name and a['inputs']==pins['selected/sources.json']
               and all(a[k]==b[k] for k in ('attempt_id','name','strategy','inputs')),'call')
        fields = [k+'='+a[k] for k in ('attempt_id','run_id','provenance_sha256')]
        demand(rows[i]==[str(i),'; '.join([name,'START',mode,role,*fields])]+['']*6
               and digest(b''.join(records[:i+1]))==events[i]['csv'],'prefix')
        path = 'id_'+name.encode().hex()+'_'+token+'/'
        demand(decode(item('selected/'+path+'START.json'))==a and b['manifest']==path+'manifest.json'
               and b['manifest_sha256']==pins['selected/'+b['manifest']],'manifest')
        attempts[token] = dict(name=name,strategy='S5',terminal='SUCCESS')
    prefix = b''.join(raw.splitlines(keepends=True)[:-1])
    inv = {k[9:]:v for k,v in pins.items() if k.startswith('selected/') and
           k not in ('selected/completion.json','selected/lifecycle.jsonl')}
    demand(last['completion_sha256']==journal[-1]['completion_sha256']==pins['selected/completion.json']
           and journal[-1]['result_sha256']==pins['selected/result.json']
           and decode(item('selected/completion.json'))==dict(attempts=attempts,inventory=inv,
                  lifecycle_prefix_sha256=digest(prefix),lifecycle_prefix_size=len(prefix)),'seal')
    return dict(role=role,run=uid,registry=pins['attempts.csv'],lifecycle=digest(raw),
                ids=list(attempts),charged=end['charged'],files=len(pins))


def fixtures():
    counters,seen=start()
    previous=stopped()
    demand(len(previous)==51 and not seen.intersection(previous),'stopped IDs')
    seen.update(previous)
    for mode,pin in TRIALS.items():
        path=folder(mode,'author').parent
        log=lines(read(path/'wave.jsonl',pin))
        demand(len(log)==62 and log[0]['calls_R']==0 and log[-1]['status']=='SUCCESS','trial')
        for i,role in enumerate(ROLES):
            part=log[1+i*30:31+i*30]
            row=publication(path/role,mode,part[1]['proof'],part[2:],seen)
            print(mode,role,row['files'],len(row['ids']))
    demand(len(seen)==392+51+156+6,'unique run and attempt IDs')
    return counters


def grant(role,check,release,pins):
    demand(role in [*ROLES,'pair'] and len(pins)==[*ROLES,'pair'].index(role) and
           len(set(pins))==len(pins) and all(re.fullmatch('[a-f0-9]{64}',s)
           for s in [check,release,*pins]),'prior receipts')
    pair=role=='pair'
    name=f'S506_{role}_01'
    base=dict(role=role,decision='GO',attempt='01',round='S506',calls=0 if pair else 26,
              cutoff='2021-12-30',counters=[9691+26*len(pins),11235],proof_sha256=check,
              queue_sha256=release,out=f'data/run/strategy40/S5/{name}'+('.jsonl' if pair else ''))
    if pair:
        return dict(base,runs=dict(zip(ROLES,pins)))
    return dict(base,author_run_sha256=pins[0] if pins else None)


def walk(check,pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in [check,*pins]),'CHECK then run receipts')
    counters,seen=start()
    proof(check)
    release=read(HERE/'S506_RELEASE.md')
    demand(re.findall(rb'^S5=.*$',release,re.M)==[b'S5=9691 S6=11235 N=20926']
           and check.encode() in release and STAMP.encode() in release,'release')
    results=[]
    for i,(role,pin) in enumerate(zip(ROLES,pins)):
        spec=grant(role,check,digest(release),pins[:i])
        raw=read(HERE/f'S506_{role}_01.json')
        demand(signature(decode(raw))==signature(spec),'grant')
        root=folder('R',role)
        log=lines(read(root.parent/'run.jsonl',pin))
        demand(log[0]['status']=='START' and log[-1]['status']=='SUCCESS'
               and log[0]['role']==log[-1]['role']==role and log[0]['grant']==digest(raw)
               and log[0]['proof']==check,'receipt')
        evidence=dict(grant=spec,sha=digest(raw),pins=dict(
            pins1734=dict(inputs=AUX,manifest=AUX),pins118=REFERENCE[role]))
        row=publication(root,'R',evidence,log[1:-1],seen)
        counters['S5']+=len(row['ids'])
        results.append(dict(row,receipt=pin,grant=digest(raw),proof=check,strategy='S5'))
    return dict(previous=STAMP,current=counters,N=sum(counters.values()),publications=results)


if __name__=='__main__':
    args=sys.argv[1:]
    if args==['fixtures']:
        print(fixtures())
    elif len(args)==2 and args[0]=='verify':
        print(proof(args[1]))
    else:
        demand(len(args) in (2,3),'CHECK and run receipts')
        print(json.dumps(walk(args[0],args[1:]),sort_keys=True,indent=2))
