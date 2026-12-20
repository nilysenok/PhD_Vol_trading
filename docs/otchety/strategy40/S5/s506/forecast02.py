"""Size generated payloads in RAM from one authenticated footer journal. No input trees."""
from collections import Counter
import os
import re
import sys
import time

from s506.forecast import (HOME,TEMP,ROLES,NAMES,SOURCES,BIND,RESERVE,SCRIPT,SAFETY,SERVICE,
                           GIB,META,require,sha,digest,packed,emit,parse_entry,checked_bytes,
                           pins as prior_pins,bounds,generator,payload,space)
from s506.inspect06 import STOP

PIN='017ce2b51281606589084fc2c1c4af2076a167b85e57de7dadcae4e0a88583b2'
COUNT={'author':((74,36),(80,180)), 'independent':((134,0),(380,0))}
TRADES={'trades','best5_ranking','best5_selected'}
TYPES=dict(ticker='string',storona='string',prichina='string',vhod='timestamp[ns]',
           vyhod='timestamp[ns]',barov='int64')
EMPTY_M={b+'/'+t for b in ('REF118','E_REF') for t in TRADES|{'decisions','orders','events','ledger'}}
EMPTY_M.update('E_REF/'+t for t in ('requests','cash','transitions'))
EMPTY_P={b+'/'+t for b in 'A AH B BY C GA Q TA TB TC'.split() for t in
         TRADES|{'cash','requests','transitions'}}


def pins():
    paths=['forecast02.py','test_forecast02_s506.py','FORECAST02.md','SCHEMA.md',
           'inspect06.py','test_inspect_s506.py']
    return {**prior_pins(),**{'s506/'+f:sha(HOME/f) for f in paths}}


def evidence():
    prior=checked_bytes(HOME/'estimate01.jsonl')
    require(digest(prior)==STOP,'wrong stop')
    begin,end=map(parse_entry,prior.splitlines())
    require(begin['event']=='START' and begin['sources']==SOURCES and begin['code']==prior_pins()
            and end['event']=='ERROR' and end['reason']=="ValueError('unequal existing type ticker')"
            and begin['calls']==end['calls']==0,'stop attributes')
    buf=checked_bytes(HOME/'schema01.jsonl')
    require(digest(buf)==PIN,'wrong footers')
    head,*reports,last=map(parse_entry,buf.splitlines())
    require(head['event']=='START' and head['prior']==STOP and head['sources']==SOURCES and
            head['method']==BIND and last['event']=='SUCCESS' and
            head['columns']=='name arrow nullable physical logical converted pandas numpy'.split()
            and all(r['calls']==0 for r in [head,*reports,last]),'incomplete diagnostic')
    require(head['code']=={f:sha(HOME/f) for f in ('inspect06.py','test_inspect_s506.py','forecast.py')},
            'changed detector')
    require(tuple(q['role'] for q in reports)==tuple(ROLES) and
            all(q['event']=='FOOTERS' for q in reports),'role order')
    return reports


def choose(role,key,counts,m,p):
    require(role in ROLES and len(counts)==2 and all(type(n) is int and n>=0 for n in counts)
            and max(counts)>0,'no nonempty witness')
    require(len(m)==len(p)>0 and all(len(x)==8 for x in m+p) and
            len({x[0] for x in m})==len(m) and
            all(a[0]==b[0] and type(a[2]) is bool and a[2] is b[2] for a,b in zip(m,p)),
            'order or nullability changed')
    if min(counts):
        require(m==p,'two populated schemas disagree')
    empty,chosen=(m,p) if not counts[0] else (p,m)
    changes=[]
    for a,b in zip(empty,chosen):
        require(b[1]!='null' and b[4]!='Null','untyped witness')
        if a==b:
            continue
        if a[1]=='double':
            require(role=='author' and key.split('/')[1] in TRADES and TYPES.get(a[0])==b[1]
                    and a[3:5]==['DOUBLE','None'],'unexpected numeric column')
        else:
            require(a[1]=='null' and a[3:5]==['INT32','Null'],'unexplained type difference')
        changes.append([a[0],a[1],b[1]])
    if not min(counts):
        expect=set(TYPES) if role=='author' and key.split('/')[1] in TRADES else set()
        require(changes and {v[0] for v in changes if v[1]=='double'}==expect,'unexpected empty schema')
    return [v[:3] for v in chosen],changes


def panel(report):
    role=report['role']
    left,right,schemas=report['matrix'],report['positive'],report['schemas']
    require(set(left)==set(right) and len(left)==288 and
            {k.split('/')[0] for k in left}==set(NAMES),'addresses')
    for tbl,expected in [(left,EMPTY_M),(right,EMPTY_P)]:
        require({k for k,q in tbl.items() if not q['rows']}==expected and
                all(x['empty'] is (x['rows']==0) and re.fullmatch('[a-f0-9]{64}',x['sha'])
                    for x in tbl.values()),'length status')
    require(len(EMPTY_M)==17 and len(EMPTY_P)==60 and not EMPTY_M&EMPTY_P and
            set(report['differences'])==EMPTY_M|EMPTY_P,'empty inventory')
    require(all(digest(packed(cols))==k for k,cols in schemas.items()),'field digest')
    parts,proof=[],[]
    totals=[Counter(),Counter()]
    for key in sorted(left,key=lambda x:(NAMES.index(x.split('/')[0]),x)):
        name,kind=key.split('/')
        a,b=left[key],right[key]
        m,p=[schemas[q['schema']] for q in (a,b)]
        cols,changes=choose(role,key,(a['rows'],b['rows']),m,p)
        if changes:
            prev=report['differences'][key]
            require(prev['order'] and prev['fields']==[[i,x,y] for i,(x,y) in enumerate(zip(m,p))
                    if x!=y],'unaligned diagnostics')
            totals[int(not b['rows'])].update(x[1] for x in changes)
        maximum=bounds(name,kind)
        require(maximum>=max(a['rows'],b['rows']),'size bound')
        if kind in ('cash','requests'):
            required=['chain','binary'] if kind=='cash' else ['full_chain','string']
            require(required in [q[:2] for q in cols],'missing reserve signature')
        parts.append((name,kind,maximum,cols))
        proof.append([name,kind,a['sha'],a['rows'],b['sha'],b['rows'],
                      'matrix_02' if a['rows'] else 'positive_01',changes])
    require(tuple((v['null'],v['double']) for v in totals)==COUNT[role],'substitution count')
    return parts,proof


def measure(log,mod,report):
    started=time.monotonic()
    role=report['role']
    block=os.statvfs(TEMP).f_frsize
    shape,proof=panel(report)
    emit(log,'SCHEMA',role=role,specs=shape,rows=sum(s[2] for s in shape),
         block=block,bindings=proof,empty_counts=COUNT[role],free=space())
    items=[]
    for spec in shape:
        name,kind,n,_=spec
        blob=payload(mod,spec)
        full=(len(blob)+block-1)//block*block+META
        items.append(dict(name=name,kind=kind,rows=n,sha=digest(blob),charge=full,size=len(blob)))
        del blob
    charge=sum(x['charge'] for x in items)+SERVICE+SAFETY
    emit(log,'MEASURED',role=role,items=items,charge=charge,seconds=time.monotonic()-started,free=space())
    return charge


def run(num):
    log=HOME/'estimate02.jsonl'
    require(num=='02' and TEMP.resolve()==TEMP and not os.path.lexists(log),'fresh attempt')
    fixed=pins()
    emit(log,'START',code=fixed,sources=SOURCES,prior=STOP,diagnostic=PIN,method=BIND,
         generator=SCRIPT,limit=GIB,service=SERVICE,safety=SAFETY,meta=META,reserve=RESERVE)
    try:
        space()
        reports=evidence()
        amounts=[]
        mod=generator()
        for report in reports:
            value=measure(log,mod,report)
            amounts.append(value)
            print(report['role'],value,flush=True)
        require(fixed==pins() and reports==evidence(),'seal changed')
        status='FITS' if max(amounts)<=GIB else 'OVER_LIMIT'
        emit(log,status,charges=amounts,free=space())
        print(status,sha(log))
    except BaseException as exc:
        emit(log,'ERROR',reason=repr(exc))
        raise


if __name__=='__main__':
    run(*sys.argv[1:])
