"""Reconcile the 16 call identifiers with the leader's frozen counter and local CSV bytes."""
import csv
import io

from envelope import TEMP,ROLES,HERE as PREFLIGHT,require,sha
from c131_budget import checked_bytes,parse_entry
from c104_registry import HEADER

ACT = {'C131_COUNT_02.jsonl':'e198b23432a340e90bbb6e90a4f9b698a4d5b1b588289b803df31dea8d0ea51c'}
IDS = ['C131:'+x+'-S6' for x in 'CTRL REF118 BASE LEFT RIGHT OLD DAY T'.split()]


def read(path,digest):
    raw = checked_bytes(path)
    require(sha(raw)==digest,'attempt digest')
    return list(map(parse_entry,raw.splitlines()))


def verify():
    first,end = read(PREFLIGHT.parents[1]/'C131_COUNT_02.jsonl',next(iter(ACT.values())))
    require(first['event']=='START' and end['event']=='PASS' and first['calls']==end['calls']==0
            and end['prior']==dict(S5=9459,S6=11075) and sum(end['prior'].values())==end['N0']==20534,
            'base ledger')
    old = end['roles']['author_01']
    path = TEMP/'C131_author_01'
    require([e['event'] for e in read(path/'run.jsonl',old['log'])]==['START','BOOT','ERROR']
            and [e['status'] for e in read(path/'author/selected/lifecycle.jsonl',old['lifecycle'])]
            ==['RUN_START','RUN_ERROR'] and old['starts']==0,'failed BOOT')
    unique = set()
    for role in ROLES:
        info = end['roles'][role+'_02']
        root = TEMP/('C131_'+role+'_02')
        data = read(root/'run.jsonl',info['log'])
        logs = read(root/role/'selected/lifecycle.jsonl',info['lifecycle'])
        attempts = [e for e in logs if e['status']=='START']
        require(logs[-1]['status']=='RUN_SUCCESS' and data[-1]['event']=='SUCCESS'
                and [e['start'] for e in data if e['event']=='CALL']==attempts
                and [e['name'] for e in attempts]==IDS and info['starts']==len(attempts)==8,
                'ledger sequence')
        buf = io.StringIO(newline='')
        writer = csv.writer(buf)
        writer.writerow(HEADER)
        for i,e in enumerate(attempts):
            key = [e[k] for k in ('role','run_id','attempt_id','name')]
            require(key==info['keys'][i] and e['role']==role and e['attempt_id'] not in unique,'call identity')
            unique.add(e['attempt_id'])
            txt = e['name']+'; START; R T-S6'+''.join('; '+field+'='+e[field]
                    for field in ('attempt_id','run_id','provenance_sha256'))
            writer.writerow([i+1,txt,*['']*6])
        actual = checked_bytes(root/role/'attempts.csv')
        require(buf.getvalue().encode()==actual and sha(actual)==info['csv'],'attempt CSV')
    require(end['current']==dict(S5=9459,S6=11075+len(unique))
            and sum(end['current'].values())==end['N']==20550,'final count')
    return end['N']
