"""Descriptive cross-round comparison limited to nine previously released S5 aggregates."""
from collections import defaultdict
from decimal import Decimal as D
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
S5=HERE.parent
OLD=['d90e3e1b40ce9b1d851a8e21cc98a2d9fc4217dec1ece313462981dca6f55248',
     'eedf5cc33bf02463af9e0a56c72748c7c202bbc274fd46013f92440ac8b51f33']
TARGET={'sh':D('1.28'),'annual':D('1.8'),'dd':D('-1.9'),'days':D('57.8')}
RESIDUAL=('xs','k','dd','days')
PARTS=('R1','R2')


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path,pin):
    assert path.resolve(strict=True)==path and path.stat().st_nlink==1
    raw=path.read_bytes()
    assert digest(raw)==pin
    return raw


def release(n,pin):
    assert n in (1,2,3) and (n==3 or pin==OLD[n-1])
    root=S5/f'report0{n}'
    stem=('published' if n==1 else f'published50{n}')+'_R_01'
    start,end=map(json.loads,read(root/(stem+'.jsonl'),pin).splitlines())
    assert start['event']=='START' and end['event']=='SUCCESS' and start['calls']==end['calls']==0
    data={}
    for k in ('scores','clock','slices'):
        item=end['files'][k]
        raw=read(root/stem/(k+'.jsonl'),item['sha'])
        header,*chunks=[json.loads(line,parse_float=D) for line in raw.splitlines()]
        assert len(raw)==item['bytes'] and item['rows']==header['rows']
        fields=header['columns']
        assert len(fields)==len(set(fields))
        assert all(1<=len(c)<=16 and all(len(r)==len(fields) for r in c) for c in chunks)
        rows=[dict(zip(fields,x)) for c in chunks for x in c]
        assert len(rows)==item['rows']
        data[k]=rows
    return data


def close(x,y):
    assert abs(D(x)-D(y))<=D('2e-12'),(str(x),str(y))


def points(n,t):
    scores={q['book']:q for q in t['scores']}
    assert len(scores)==len(t['scores'])==[18,20,24][n-1]
    cash={(q['book'],q['part']):q for q in t['clock']}
    assert len(cash)==2*len(scores)==len(t['clock'])
    total={q['book']:q for q in t['slices'] if q['group']=='total'}
    assert scores.keys()==total.keys()
    for k,s in scores.items():
        w=total[k]
        legs=[cash[k,p] for p in PARTS]
        assert w['buy']==s['trades']==sum(q['n'] for q in legs)
        close(w['net'],sum(q['net'] for q in legs))
        close(w['net']-w['rf'],w['xs'])
        close(w['xs'],sum(q['x'] for q in legs))
        close(w['fee'],w['u']*D('0.0005'))
        close(w['net']+w['fee'],sum(w[f] for f in ('gn','gi','b','dv')))
        amount=sum(q['k'] for q in legs)
        close(amount,sum(q['reduced'] for q in legs))
        for q in legs:
            close(q['entry_net']-q['entry_out'],q['k'])
        goals={k:D(s[k]) for k in TARGET}
        assert all(s['target_'+f]==(goals[f]>=v) for f,v in TARGET.items())
        family='reference' if k=='REF118' else ('shared' if k.startswith('E_') else 'day')
        own=k.removeprefix('E_')
        primary=sum(s['gate_'+f] for f in ('sh','positive','measure','dd','w5'))
        yield dict(id=f'{n:02d}/{k}',round=n,name=k,family=family,primary=primary,
                   strict_order=n!=1,main=own in ('A','B','C'),buys=int(w['buy']),
                   target=sum(goals[f]>=v for f,v in TARGET.items()),**goals,
                   **{f:D(w[f])*100 for f in ('xs','net','fee','rf')},k=amount*100,
                   gaps={f:v-goals[f] for f,v in TARGET.items()})


def frontier(items,fields):
    """Same vector counts once. Keep all labels even when coordinates coincide."""
    groups=defaultdict(list)
    for row in items:
        groups[tuple(Fraction(row[k]) for k in fields)].append(row['id'])
    survivors=[]
    for vector,names in groups.items():
        if not any(other!=vector and all(b>=a for a,b in zip(vector,other)) for other in groups):
            survivors.append(names)
    return dict(rows=len(items),different=len(groups),front=survivors)


def summary(points):
    out=[]
    for slots in ((1,),(2,),(3,),(1,2,3)):
        for f in ('day','shared'):
            family=[q for q in points if q['family']==f and q['round'] in slots]
            for kind in ('all','active','central'):
                scope=[q for q in family if kind=='all' or q['buys'] and
                       (kind=='active' or q['main'] or q['name']=='E_REF')]
                out.append(dict(rounds=list(slots),family=f,scope=kind,
                           goals=frontier(scope,TARGET),residual=frontier(scope,RESIDUAL)))
    return out


def run(num,pin,ledger):
    assert re.fullmatch('[0-9]{2}',num) and all(re.fullmatch('[a-f0-9]{64}',k) for k in [pin,ledger])
    target=HERE/('triple'+num+'.jsonl')
    with target.open('x') as out:
        def log(status,**details):
            print(json.dumps(dict(event=status,calls=0,**details),sort_keys=True,default=str),
                  file=out,flush=True)
            os.fsync(out.fileno())
        code=Path(__file__).resolve()
        source=digest(code.read_bytes())
        log('START',code=source,pins=[*OLD,pin],ledger=ledger)
        try:
            rows=read(S5/'RESULTS.csv',ledger).decode().splitlines()
            assert len(rows)==4 and rows[-1].startswith('3,')
            items=[]
            for n,p in enumerate([*OLD,pin],1):
                group=list(points(n,release(n,p)))
                for q in group:
                    log('BOOK',point=q)
                items.extend(group)
            for record in summary(items):
                log('FRONT',**record)
            assert len(items)==62
            assert read(S5/'RESULTS.csv',ledger) and read(code,source)
        except BaseException as e:
            log('ERROR',reason=repr(e))
            raise
        log('SUCCESS',books=len(items),inputs=9)
    print(digest(target.read_bytes()))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    run(*sys.argv[1:])
