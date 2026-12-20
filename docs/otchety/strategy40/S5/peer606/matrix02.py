"""One peer check with the original 39 signatures and reversible pair decisions."""
import json
import sys
from math import fsum
from .invariants import sign
from .periods import number,flag
from .universe import PRIMARY,YEARS

from .invariants import require
from .labels import translate, preserved
from .matrix import (HERE, S6, DIRECTORY, GRANT, program, grants, seals, read, versioned,
                     digest, decode, audit)
from .record import packed, receipt

STOP = 'd6f0d9e39ee3e2cc1afdff394a43024c704b6fa690aa1ee021116cf533a05cf1'
LABELS = '1b2a07a0fe047a30bbd454866714ec8ea318bcbc6e8ef22b90842ad420d94709'
ADDED = ('matrix02.py','labels.py','MATRIX02.md','test_labels_s606.py','test_gate_peer_s606.py')


def confirm(journal, expected, raw):
    require(digest(journal)==expected,'wrong prior SHA')
    start, last = map(json.loads,journal.splitlines())
    require(start['event']=='START' and last['event']=='STOP' and
            start['calls']==last['calls']==0 and start['scope']['folder']==DIRECTORY.name
            and last['detail']==str(('bool','PASS')),'previous stop')
    require(start['pins']==raw,'changed bindings in 01')


def snapshots():
    return {**program(),**{k:v for k,(_,v) in GRANT.items()}}


def inputs():
    raw=snapshots()
    confirm(versioned(HERE/'matrix01.jsonl','18aae3613'),STOP,raw)
    require(digest(versioned(S6/'LABELS.md','ee692de98'))==LABELS,'label binding')
    return {**raw,'LABELS.md':LABELS,**{f:digest(versioned(HERE/f,'HEAD')) for f in ADDED},'matrix01.jsonl':STOP}


def sides(tables):
    out=[]
    values={}
    for v in tables['omissions']:
        key = tuple(v[k] for k in ('a','b','part','metric'))
        flag(v['change'])
        if v['axis']=='Y' and flag(v['active']):
            values.setdefault(key,[]).append(number(v['effect']))
    for p in tables['pairs']:
        a,b,part=p['a'],p['b'],p['part']
        if (a,b) not in PRIMARY:
            continue
        for m in ('X','K'):
            key=a,b,part,m
            require(len(values[key])==len(YEARS[part]),'active years',key)
            y=fsum(values[key])
            direct=(number(p[m+'_a'])-number(p[m+'_b']))/100
            delta=number(p['delta_'+m])/100
            if len(set(map(sign,(y,direct,delta))))>1:
                out.append([*key,y,direct,delta])
    return out


def work(pins):
    require(inputs()==pins,'program drift before read')
    bindings=seals(grants())
    data={f:read(DIRECTORY/(f+'.csv')) for f in bindings}
    tables=decode(data,bindings)
    backup=digest(packed(tables))
    converted, counts=translate(tables)
    result=audit(converted,None)
    preserved(tables,converted)
    require(backup==digest(packed(tables)) and tables==decode(data,bindings),
            'untouched source cells')
    require(inputs()==pins and seals(grants())==bindings,'binding drift')
    return dict(**result,files={k:s.digest for k,s in bindings.items()},
                statuses=counts,original=backup,side_sign_changes=sides(tables))


def run():
    initial=inputs()
    return receipt(HERE/'matrix02.jsonl',initial,
                   dict(label='matrix_01',folder=DIRECTORY.name,files=39,rows=69048,trial='02'),
                   lambda:work(initial))


if __name__=='__main__':
    require(sys.argv[1:]==['02'],'only 02')
    print(run())
