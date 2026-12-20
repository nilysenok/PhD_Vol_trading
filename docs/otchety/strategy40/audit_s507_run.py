"""Проверка регистраций С5-07 и привязок двух попыток CHECK. Только служебные поля."""
import csv
import json
import re
import sys
from audit_c131 import HERE, demand, lines, read
from audit_s5ctrl import HEADER
from audit_s505_run import decode, GOALS
from audit_s506_run import AUX, REFERENCE
from audit_s607_check import baseline as start, PRIOR as STAMP
from audit_s507 import (BASE, PINS as TRIALS, ORDER as BOOKS, ORIGIN as SOURCE, ROLES,
                        digest, signature, METHOD)

ORDER=['S5-07:'+x for x in BOOKS]
GIB=2**30
STOP='3e8d138f2def27e1c79c26293eb24edd4bb5ca315a094ddfa17264c3f7e61372'
LOGS={
    's507_01.jsonl':'e6c0b4b5f0acd06a2539aedeb512ede8631c6c63eb8ae0fb39edd66ca81071dc',
    's507_plan_01.jsonl':'96491149f372e48651c8f8c0edcf9ab3130fdcad86ba709dd832ca9639b2aff7',
    's507_disk_01.jsonl':'1a21966b3bb193ec3989224ae216cb8d45d0dc3d572958886d04500e60710d6e',
}


def external():
    result=[]
    for i,(name,pin) in enumerate(LOGS.items()):
        entries=lines(read(HERE/name,pin))
        field,time=('status','at') if i==0 else ('event','utc')
        for row in entries:
            row.pop(time)
        last='SUCCESS' if not i else 'PASS'
        role_count=(6,2,2)[i]
        demand([r[field] for r in entries]==['START']+['ROLE']*role_count+[last]
               and all(r['calls']==0 for r in entries),'external order')
        result.append(dict(name=name,sha=pin,roles=role_count,terminal=last,
                           normalized=signature(entries),calls=0))
    return result


def technical(old,new,prior):
    demand(old['control']==new['control'] and old['source']==new['source']
           and signature(old['source'])==METHOD,'synthetic input or control changed')
    changed={k.split('/')[-1]:pin for k,pin in old['files'].items()
             if new['files'].get(k)!=pin and k.startswith('S5/s507/')}
    demand(set(changed)=={'check.py','admission.py','test_check_s507.py','test_admission_s507.py'}
           and prior==dict(stop=STOP,package=digest(b''),old=changed,events=4,exit=2),'changed files')
    expected=old['files'].copy()
    for name in changed:
        key='S5/s507/'+name
        expected[key]=new['files'][key]
    for name in ('recovery.py','test_recovery_s507.py','ENTRY02.md','__init__.py','check01.jsonl'):
        key='S5/s507/'+name
        expected[key]=new['files'][key]
    demand(expected==new['files'] and expected['S5/s507/check01.jsonl']==STOP
           and expected['S5/s507/__init__.py']==digest(b''),'extra changes')


def coverage(mode,c):
    demand(c['count']==80 and c['omissions']==1640,'trial scope')
    counts=[c[k] for k in ('supported','complete','core','enough','zeros','sign_changes')]
    demand(counts==([80,80,56,1640,1720,1554] if mode=='matrix' else [0]*6),'coverage')
    if mode=='matrix':
        demand((c['minimum_dates'],c['minimum_papers'])==(24,10),'minimum')


def proof(check):
    old=lines(read(SOURCE/'check01.jsonl',STOP))
    demand([r['status'] for r in old]==['START','BOUND','TEST','ERROR'] and
           all(r['calls_R']==0 for r in old) and old[2]['exit']==2
           and 'import file mismatch' in old[2]['output']
           and digest(old[2]['output'].encode())==old[2]['digest'],'first collection')
    rows=lines(read(SOURCE/'check02.jsonl',check))
    demand([r['status'] for r in rows]==['START','BOUND','TEST','CONTROL','PLACEMENT',
           'PAIR','PAIR','PAIR','PASS'] and all(type(r['calls_R']) is int and r['calls_R']==0
           for r in rows),'CHECK order')
    start,end=rows[0],rows[-1]
    tests=rows[2]
    demand(tests['test']=='pytest' and tests['exit']==0 and
           digest(tests['output'].encode())==tests['digest'] and
           re.search(r'\b[1-9][0-9]* passed',tests['output']) and 'failed' not in tests['output'],
           'test completion')
    sources=rows[1]['sources']
    technical(old[1]['sources'],sources,sources['prior_check'])
    expected=start['expected']
    demand(start['mode']=='SYNTHETIC' and start['version']=='02' and
           expected==dict(old[0]['expected'],package=digest(b''),stop=STOP) and
           expected['method']==METHOD and expected['pairs']==TRIALS and
           expected['files'].items()<=sources['files'].items() and
           end['original_calls']==end['all_ids']==156 and sources['files']['S606_COUNT_01.json']==STAMP
           and signature(sources)==end['source_sha'],'CHECK binding')
    for key,pin in sources['files'].items():
        demand('..' not in key.split('/') and not key.startswith('/'),'source location')
        read(HERE/key,pin)
    placed=rows[4]['item']
    demand(placed==dict(tables=576,files=2088,replay=external(),
             allowance=dict(author=886681600-2**24-294912,independent=987144192-2**24-294912)),'placement')
    demand(rows[3]['item']==dict(sha256=sources['files']['S5/candidate/check02.jsonl']),'control')
    for (mode,pin),r in zip(TRIALS.items(),rows[5:8]):
        item=r['item']
        demand((item['name'],item['journal'],item['original'],item['maximum'])==
               (mode,pin,52,0),'trial witness')
        coverage(mode,item['coverage'])
    return len(sources['files'])


def folder(mode,role):
    demand(role in ROLES and mode in [*TRIALS,'R'],'scope')
    if mode=='R':
        return BASE/f'S507_{role}_01'/role
    suffix='01'
    return BASE/f'candidate507_{mode}_{suffix}'/role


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
           and meta['role']==role and meta['mode']==mode and meta['round']=='S5-07'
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
    for mode,pin in TRIALS.items():
        path=folder(mode,'author').parent
        log=lines(read(path/'wave.jsonl',pin))
        demand(len(log)==62 and log[0]['calls_R']==0 and log[-1]['status']=='SUCCESS','trial')
        for i,role in enumerate(ROLES):
            part=log[1+i*30:31+i*30]
            row=publication(path/role,mode,part[1]['proof'],part[2:],seen)
            print(mode,role,row['files'],len(row['ids']))
    demand(len(seen)==496+156+6,'unique run and attempt IDs')
    return counters


def grant(role,check,release,pins):
    demand(role in [*ROLES,'pair'] and len(pins)==[*ROLES,'pair'].index(role) and
           len(set(pins))==len(pins) and all(re.fullmatch('[a-f0-9]{64}',s)
           for s in [check,release,*pins]),'prior receipts')
    pair=role=='pair'
    name=f'S507_{role}_01'
    base=dict(role=role,decision='GO',attempt='01',round='S507',calls=0 if pair else 26,
              cutoff='2021-12-30',counters=[9743+26*len(pins),11287],proof_sha256=check,
              queue_sha256=release,out=f'data/run/strategy40/S5/{name}'+('.jsonl' if pair else ''))
    if pair:
        return dict(base,runs=dict(zip(ROLES,pins)))
    return dict(base,author_run_sha256=pins[0] if pins else None)


def walk(check,pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in [check,*pins]),'CHECK then run receipts')
    counters,seen=start()
    proof(check)
    release=read(HERE/'S507_RELEASE.md')
    demand(re.findall(rb'^S5=.*$',release,re.M)==[b'S5=9743 S6=11287 N=21030']
           and check.encode() in release and STAMP.encode() in release,'release')
    results=[]
    for i,(role,pin) in enumerate(zip(ROLES,pins)):
        spec=grant(role,check,digest(release),pins[:i])
        raw=read(HERE/f'S507_{role}_01.json')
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
