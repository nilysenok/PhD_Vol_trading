"""Reconcile S5-01 start events and role inventories without reading trading metrics."""
import csv
import json
import re
import sys

from audit_c131 import demand, lines, read, unique
from audit_s5ctrl import BASE, HEADER, ROLES, S5, sha

DAY = 'AI AD A BP B CM CQ C'.split()
ORDER = ['S5-01:'+k for k in ['REF118','E_REF',*DAY,*['E_'+s for s in DAY]]]


def publication(folder,mode,role,proof,events,seen):
    demand(role in ROLES and mode in ('cash','positive','R') and folder.name==role
           and folder.parent.parent==BASE,'role')
    pattern = 'S501_'+role if mode=='R' else 'candidate05_'+mode
    demand(re.fullmatch(pattern+'_[0-9]{2}',folder.parent.name),'path')
    demand([v['status'] for v in events]==['BOOT']+['CALL']*18+['PUBLISHED']
           and all(v['role']==role for v in events),'order')
    boot,end = events[0],events[-1]
    run = boot['run_id']
    demand(re.fullmatch('[a-f0-9]{32}',run) and run not in seen and proof==end['proof'],'identity')
    seen.add(run)
    pins = end['files']
    actual = {}
    logical = 0
    for p in folder.rglob('*'):
        demand(not p.is_symlink(),'link')
        if p.is_file():
            buf = read(p)
            logical += len(buf)
            actual[p.relative_to(folder).as_posix()] = sha(buf)
    demand(len(pins)==247 and pins==actual and logical==end['logical']
           and sum(name.endswith('.parquet') for name in pins)==203,'files')
    demand(0<=end['observed']<=end['charged']<=(2**30 if mode=='R' else 2**28),'size')
    def item(name):
        return read(folder/name,pins[name])
    def obj(name):
        return json.loads(item(name),object_pairs_hook=unique)
    scope = obj('selected/provenance.json')
    source = scope['provenance']
    demand(scope['run_id']==run and source['role']==role and source['ids']==ORDER
           and source['proof']==proof and source['mode']==mode and source['round']=='S5-01'
           and source['synthetic'] is (mode!='R'),'provenance')
    initial = item('boot.jsonl')
    demand(sha(initial.splitlines(keepends=True)[0])==boot['boot'],'boot')
    first,last = lines(initial)
    raw = item('selected/lifecycle.jsonl')
    journal = lines(raw)
    demand(first['status']=='START' and last['status']=='SUCCESS' and
           [r['status'] for r in journal]==['RUN_START']+['START','SUCCESS']*18+['RUN_SUCCESS'],'lifecycle')
    demand(all(v['role']==role and v['run_id']==run and v['provenance_sha256']==scope['provenance_sha256']
               for v in journal+[first,last]),'run binding')
    lines_csv = item('attempts.csv').splitlines(keepends=True)
    records = list(csv.reader(row.decode() for row in lines_csv))
    demand(len(records)==19 and records[0]==HEADER,'registry')
    attempts = {}
    for i,name in enumerate(ORDER,1):
        a,b = journal[2*i-1:2*i+1]
        token = a['attempt_id']
        demand(a==events[i]['start'] and token not in seen and re.fullmatch('[a-f0-9]{32}',token),'START')
        seen.add(token)
        demand(a['strategy']=='S5' and a['name']==name and a['inputs']==pins['selected/sources.json']
               and all(a[k]==b[k] for k in ('attempt_id','name','strategy','inputs')),'call binding')
        attempts[token] = dict(name=name,strategy='S5',terminal='SUCCESS')
        memo = '; '.join([name,'START',mode,role]+[k+'='+a[k] for k in ('attempt_id','run_id','provenance_sha256')])
        demand(records[i]==[str(i),memo]+['']*6 and events[i]['csv']==sha(b''.join(lines_csv[:i+1])),'CSV')
        prefix = 'id_'+name.encode().hex()+'_'+token+'/'
        demand(obj('selected/'+prefix+'START.json')==a and b['manifest']==prefix+'manifest.json'
               and b['manifest_sha256']==pins['selected/'+b['manifest']],'manifest')
    prefix = b''.join(raw.splitlines(keepends=True)[:-1])
    inner = {k[9:]:v for k,v in pins.items() if k.startswith('selected/') and
             k not in ('selected/completion.json','selected/lifecycle.jsonl')}
    demand(last['completion_sha256']==journal[-1]['completion_sha256']==pins['selected/completion.json']
           and journal[-1]['result_sha256']==pins['selected/result.json']
           and obj('selected/completion.json')==dict(attempts=attempts,inventory=inner,
                  lifecycle_prefix_sha256=sha(prefix),lifecycle_prefix_size=len(prefix)),'seal')
    return dict(role=role,run=run,registry=pins['attempts.csv'],lifecycle=sha(raw),ids=list(attempts),
                charged=end['charged'],files=len(pins))


def trial(mode,number,pin):
    demand(mode in ('positive','cash') and re.fullmatch('[0-9]{2}',number),'trial')
    root = BASE/f'candidate05_{mode}_{number}'
    raw = read(root/'wave.jsonl',pin)
    log = lines(raw)
    demand(log[0]['name']==root.name and log[0]['status']=='START' and log[0]['mode']==mode,'identity')
    demand(len(log)==46 and log[-1]['status']=='SUCCESS','incomplete pair')
    seen = set()
    for i,role in enumerate(ROLES):
        entries = log[1+i*22:23+i*22]
        demand([r['status'] for r in entries[:2]]==['SETUP','OPEN']
               and all(r['role']==role for r in entries),'setup')
        result = publication(root/role,mode,role,entries[1]['proof'],entries[2:],seen)
        print(mode,role,'PASS',result['files'],len(result['ids']))
    demand(len(seen)==38 and len(log[-1]['result']['books'])==17,'books')


if __name__=='__main__':
    trial(*sys.argv[1:])
