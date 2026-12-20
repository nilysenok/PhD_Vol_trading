"""Check S6-01 through S6-05 bookkeeping without decoding any financial tables."""
import csv
import json
from pathlib import Path
import re
import sys

from audit_c131 import BASE, demand, read, lines, unique
from audit_s601 import ARMS, digest

ROLES = ('author','independent')
ORDER = ['S6-01:'+k for k in ARMS]
SECOND = ['S6-02:'+k for k in 'CTRL REF ALL N MA A TT BT TZ BZ RC C'.split()]
THIRD = ['S6-03:'+k for k in 'CTRL REF ALL IN BOUNCE EARLY A UPPER B BASE EQ C'.split()]
FOURTH = ['S6-04:'+k for k in 'CTRL REF Q LO HA HI ZB HB BOX HC A B C E_Q E_HA E_HB E_HC E_A E_B E_C'.split()]
FIFTH = ['S6-05:'+k for k in 'CTRL REF ALL AU AD AJ AF A BU BJ BF B CM CX CY CF CG CS C'.split()]
WAVES = {'S601':('S6-01:v2',ORDER,275), 'S602':('S6-02:v1',SECOND,307),
         'S603':('S6-03:v1',THIRD,307), 'S604':('S6-04:v1',FOURTH,486),
         'S605':('S6-05:v1',FIFTH,448)}


def verified_entries(folder, role, kind, grant, pin, seen, *, wave='S601'):
    demand(wave in WAVES,'unknown wave')
    version,order,files = WAVES[wave]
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
    historical = (3 if wave=='S605' else 2)*2**30
    demand(0<p['charged']<=(historical if kind=='R' else 2**28),'charge')
    demand(len(inv)==files and not any(x.is_symlink() for x in paths)
           and set(inv)=={x.relative_to(root).as_posix() for x in paths if x.is_file()},'inventory')
    if wave in ('S602','S603'):
        demand(sum(k.endswith('.parquet') for k in inv)==270,'Parquet count')
    if wave in ('S604','S605'):
        total,required = (433,'effects') if wave=='S604' else (397,'support')
        demand(sum(k.endswith('.parquet') for k in inv)==total and f'review/{required}.parquet' in inv,
               wave+' table coverage')
        demand(p['charged']>=p['observed']>=0 and
               p['logical']==sum((root/k).stat().st_size for k in inv),wave+' accounting')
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
    outside = 15 if wave in ('S604','S605') else 14
    demand(len(ends['attempts'])==count and len(ends['inventory'])==files-outside and
           all(inv['selected/'+k]==v for k,v in ends['inventory'].items()),'completion')
    if wave in ('S604','S605'):
        covered = {k[9:] for k in inv if k.startswith('selected/')}
        demand(covered==set(ends['inventory'])|{'lifecycle.jsonl','completion.json'},wave+' scope')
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


def trial(kind,num,pin):
    demand(kind in ('cash','positive') and re.fullmatch('[0-9]{2}',num),'trial')
    path = BASE/f'S601_test_{kind}_{num}.jsonl'
    records = lines(read(path,pin))
    demand([x['event'] for x in records]==['START','ROLE','SEALED','ROLE','SEALED',
           'VERIFIED','VERIFIED','REFERENCE','REFERENCE','MATCH','PASS'],'trial sequence')
    demand(records[0]['history']==0 and records[0]['kind']==kind,'history')
    seen = set()
    for i,role in enumerate(ROLES):
        loc,sealed = records[1+2*i:3+2*i]
        later = records[i+5]
        demand(loc['role']==sealed['role']==later['role']==role and sealed['pin']==later['pin']
               and sealed['count']==9,'receipt binding')
        grant = dict(role=role,kind=kind,synthetic=True,context=records[0]['context'])
        folder = Path(loc['out'])
        demand(folder==BASE/(path.stem+'_'+role),'trial path')
        out = verified_entries(folder,role,kind,grant,sealed['pin'],seen)
        demand(out['files']==later['files']==sealed['files'] and out['charged']==later['charged'],'size')
        orig = records[7+i]
        demand(orig['role']==role and orig['tables']==13 and len(orig['witness'])==17
               and orig['synthetic_originals'] and orig['max_abs']==0 and
               orig['orders']==orig['filled']==(238 if kind=='positive' else 0),'reference')
    match = records[-2]
    report = match['report']
    demand(match['calls']==0 and len(seen)==18 and set(match['decision'])==set('ABC')
           and (report['views'],report['tables'],report['positions'])==(12,234,204)
           and 0<=report['max_abs']<2e-12,'comparison')
    print(kind,num,'PASS',len(seen),report['rows'],report['max_abs'])


if __name__=='__main__':
    trial(*sys.argv[1:])
