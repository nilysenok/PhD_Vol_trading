"""Reconcile S5-05 bookkeeping without decoding strategy output or running a strategy."""
import csv
import json
import re
import sys

from audit_c131 import HERE, demand, lines, read, unique
from audit_s5ctrl import HEADER
from audit_s505 import BASE, BOOKS, GIB, PINS, ROLES, SOURCE, digest
from audit_s504_run import STAMP as PRIOR, start as baseline

STAMP = 'f0007ef0094b7b821a8c53283ce8b636c3ee37ef1c040b7b7e0b39c771afeff4'
S504 = '47f50990fd16c26dc6316a0f3dd4d3126274e4d9d2b18f95e2f930972dfbaa7e'
CHECK = '79859d7c97ae568584e37acd9ee5b70e10c6eb58af19beb0c2b3998417743516'
GOALS = '2894f1c38f34879663a720825b007f9523a9b150dfe0c4df1411608a70fe65e0'
ORDER = ['S5-05:'+x for x in BOOKS]


def decode(raw):
    return json.loads(raw,object_pairs_hook=unique)


def advance(counters,ids,act,prior,strategy,count):
    demand(act['event']=='PASS' and act['previous']==prior and len(act['publications'])==2,'stamp')
    for role,entry in zip(ROLES,act['publications']):
        demand(entry['strategy']==strategy and entry['role']==role and len(entry['ids'])==count,'prior')
        before = len(ids)
        ids.update(entry['ids'])
        demand(len(ids)==before+count,'duplicate')
        counters[strategy] += count
    demand(counters==act['current'] and sum(counters.values())==act['N'],'counters')


def start():
    counters,ids = baseline()
    advance(counters,ids,decode(read(HERE/'S504_COUNT_01.json',S504)),PRIOR,'S5',26)
    advance(counters,ids,decode(read(HERE/'S604_COUNT_01.json',STAMP)),S504,'S6',20)
    demand(counters==dict(S5=9639,S6=11197),'D-199 start')
    proof = lines(read(SOURCE/'check01.jsonl',CHECK))
    demand(proof[-1]['status']=='PASS' and proof[-1]['original_calls']==156
           and all(r['calls_R']==0 for r in proof),'CHECK')
    return counters,ids


def publication(root,mode,proof,events,seen):
    role = root.name
    demand(role in ROLES and mode in [*PINS,'R'] and root.parent.parent==BASE,'scope')
    group = 'S505_'+role if mode=='R' else 'candidate505_'+mode
    demand(root.parent.name==group+'_01' and root.resolve()==root,'location')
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
           and 0<=end['observed']<=end['charged']<=(2*GIB if mode=='R' else GIB//4),'budget')
    provenance = decode(item('selected/provenance.json'))
    meta = provenance['provenance']
    h = digest(json.dumps(meta,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode())
    demand(h==provenance['provenance_sha256'] and provenance['run_id']==uid
           and meta['target_csv']['sha256']==GOALS and meta['synthetic'] is (mode!='R')
           and meta['role']==role and meta['mode']==mode and meta['round']=='S5-05'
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
    counters,seen = start()
    size = len(seen)
    for mode,pin in PINS.items():
        root = BASE/f'candidate505_{mode}_01'
        log = lines(read(root/'wave.jsonl',pin))
        demand(len(log)==62 and log[0]['calls_R']==0 and log[-1]['status']=='SUCCESS','trial')
        for i,role in enumerate(ROLES):
            part = log[1+i*30:31+i*30]
            row = publication(root/role,mode,part[1]['proof'],part[2:],seen)
            print(mode,role,row['files'],len(row['ids']))
    demand(len(seen)==size+162,'fixture IDs')
    return counters


def walk(pins):
    demand(1<=len(pins)<=2 and len(set(pins))==len(pins)
           and all(re.fullmatch('[a-f0-9]{64}',p) for p in pins),'supply author then independent hashes')
    counters,seen = start()
    release = read(HERE/'S505_RELEASE.md')
    demand(re.findall(rb'^S5=.*$',release,re.M)==[b'S5=9639 S6=11197 N=20836'],'release')
    old = decode(read(HERE/'S504_COUNT_01.json',S504))['publications'][-2:]
    results = []
    for i,(role,pin) in enumerate(zip(ROLES,pins)):
        name = f'S505_{role}_01'
        spec = dict(role=role,decision='GO',attempt='01',round='S505',calls=26,cutoff='2021-12-30',
                    counters=[counters['S5'],counters['S6']],proof_sha256=CHECK,queue_sha256=digest(release),
                    author_run_sha256=pins[0] if i else None,out=f'data/run/strategy40/S5/{name}')
        raw = read(HERE/(name+'.json'))
        demand(json.dumps(decode(raw),sort_keys=True)==json.dumps(spec,sort_keys=True),'grant')
        root = BASE/name
        log = lines(read(root/'run.jsonl',pin))
        demand(log[0]['status']=='START' and log[-1]['status']=='SUCCESS'
               and log[0]['role']==log[-1]['role']==role and log[0]['grant']==digest(raw)
               and log[0]['proof']==CHECK,'receipt')
        prior = lines(read(BASE/f'S504_{role}_01/run.jsonl',old[i]['receipt']))
        proof = dict(grant=spec,sha=digest(raw),pins=prior[-2]['proof']['pins'])
        row = publication(root/role,'R',proof,log[1:-1],seen)
        counters['S5'] += len(row['ids'])
        results.append(dict(row,receipt=pin,grant=digest(raw),proof=CHECK,strategy='S5'))
    return dict(previous=STAMP,current=counters,N=sum(counters.values()),publications=results)


if __name__=='__main__':
    result = fixtures() if sys.argv[1:]==['fixtures'] else walk(sys.argv[1:])
    print(json.dumps(result,sort_keys=True,indent=2))
