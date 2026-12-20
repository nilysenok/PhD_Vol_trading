"""Verify the synthetic S5-06 matrix, including all free-space samples and trigger times."""
import json
from datetime import datetime
from audit_s506_prefix import (HERE, BASE, BOOKS, ROLES, ARMS, SOURCE, PINS, GIB,
                               PREFIX, STOP_PIN, demand, digest, lines, read, role_files, signals, stopped)

MIB=2**20
CAP=512*MIB
RESERVE=9*GIB+256*MIB
ACT='e18873705b7e97e93b93094bbafe9bc17c9b1be167d1bb411b3cc0ba67e2a4a2'
METHOD='2d828f34bdb7c46cd29a64668d22ce5a916472627dfe7f3f447d5db261254eed'
MATRIX='901020a3573d583ae0d24f154897b355d9a3e976f06a35f4762455c74d2e22cc'


def signature(value):
    return digest((json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode())


def check_meter(entry):
    stats=entry['measure']
    role=entry['role']
    rows=stats['records']
    demand(stats['sha256']==signature(rows) and len(rows)>=2,'records')
    demand(stats['fields']=='ns phase free fall observed estimate logical remaining charge physical cause'.split()
           and stats['role']==role and role in ROLES,'meter identity')
    demand(stats['limit']==CAP-stats['oracle']-8*MIB and 0<stats['oracle']<CAP-24*MIB
           and stats['reserve']==RESERVE and stats['pending']==(CAP if role=='author' else 0),'quotas')
    prev,stamp,total=rows[0][2],-1,0
    for j,(ns,stage,free,fall,observed,est,logical,hold,charge,physical,result) in enumerate(rows):
        demand(ns>=stamp and min(free,observed,est,logical,hold,charge,physical)>=0,'readings')
        demand(fall==max(0,prev-free) and total+fall==observed,'charge movement')
        if j==0:
            demand(stage=='INITIAL' and result=='OBSERVE' and not (physical or charge),'initial')
        else:
            demand(stage=='CHECK' and result=='PASS','successful operation')
            buffer=hold+262144+2*16384
            demand(free>=RESERVE+stats['pending']+buffer+physical,'free space')
            demand(max(observed,est)+charge+buffer<=stats['limit'],'role limit')
        prev,stamp,total=free,ns,observed
    demand((total,est,logical,max(total,est))==
           tuple(entry[k] for k in ('observed','estimate','logical','charged')),'final charges')
    facts=dict(count=len(rows),observed=total,minimum=min(r[2] for r in rows),
               maximum_drop=max(r[3] for r in rows),stops=[])
    demand(entry['meter_summary']==facts,'meter summary')
    return facts


def verify():
    seen=stopped()
    for mode,pin in PINS.items():
        past=lines(read(BASE/f'candidate506_{mode}_01/wave.jsonl',pin))
        seen.update(r['start']['attempt_id'] for r in past if r['status']=='CALL')
    demand(len(seen)==155,'previous artificial IDs')
    folder=BASE/'candidate506_matrix_02'
    rows=lines(read(folder/'wave.jsonl',MATRIX))
    expected=['SETUP','OPEN','BOOT']+['CALL']*26+['PUBLISHED']
    demand([e['status'] for e in rows]==['START']+expected*2+['SUCCESS'],'receipt order')
    start=rows[0]
    change=start['matrix02']
    demand(start['cap']==CAP and start['reserve']==RESERVE and start['mode']=='matrix'
           and start['name']==folder.name and start['calls_R']==0,'scope')
    demand(change['act']==ACT and read(HERE/'S5_BUDGET06_02.md',ACT)
           and change['previous']==STOP_PIN and change['prefix']==PREFIX
           and change['sources']==signature(start['sources']) and signature(change)==METHOD,'method')
    for paths in (change['modules'],start['sources']['s506']):
        for name,pin in paths.items():
            path=(SOURCE/name).resolve(strict=True)
            demand(HERE in path.parents,'module location')
            read(path,pin)
    # From the 17 fixed profiles in POWER06, repeated for 34 Wednesdays per year.
    expected_counts=dict(zip(ARMS,[238*n for n in (13,13,3,3,1,13,6,7,4,12,9,6)]))
    for j,role in enumerate(ROLES):
        stream=rows[1+30*j:31+30*j]
        charge=role_files(folder/role,start,stream,seen)
        stats=check_meter(stream[-1])
        actual=signals(folder/role,stream[-1])
        demand(actual==expected_counts,'matrix rights by book')
        print(role,charge,stats,stream[-1]['timers'])
    result=rows[-1]['result']
    demand(len(seen)==207 and result['maximum']==result['ref']['max_abs_table_delta']==0
           and all(len(result['roles'][r])==17 for r in ROLES),'parity')
    books=result['books']
    demand(set(books)==set(BOOKS[1:]),'book names')
    for name,value in expected_counts.items():
        demand(books[name]['trades']==books['E_'+name]['trades']==value,'day order coverage')
    c=result['coverage']
    demand((c['primary'],c['extra'],c['count'],c['supported'],c['core'])==(25,16,80,80,44)
           and c['omissions']==c['enough']==1640 and c['minimum_dates']>=68
           and c['minimum_papers']>=16,'matching')
    return c


def timing():
    """Single execution, both measured algorithms included in the observed elapsed time."""
    for mode,pin in {**PINS,'matrix':MATRIX}.items():
        name='candidate506_'+mode+('_02' if mode=='matrix' else '_01')
        log=lines(read(BASE/name/'wave.jsonl',pin))
        demand(log[0]['status']=='START' and log[-1]['status']=='SUCCESS','timing bounds')
        start,end=[datetime.fromisoformat(log[i]['time']) for i in (0,-1)]
        timers=[log[i]['timers'] for i in (30,60)]
        demand(timers[0]['requests']==timers[1]['requests'],'size')
        def seconds(*keys):
            return sum(t[k+'_ns'] for t in timers for k in keys)/1e9
        old=seconds('dense','direct')
        new=seconds('sparse','indexed')
        yield mode,timers[0]['requests'],old,new,old/new,old-new,(end-start).total_seconds()


if __name__=='__main__':
    print(verify())
    for row in timing():
        print(*row)
