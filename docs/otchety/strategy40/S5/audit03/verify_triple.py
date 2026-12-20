"""Reproduce the two fronts by pairwise enumeration and print additive effects from 9 published tables."""
from decimal import Decimal as D
from itertools import permutations
import json
from triple import HERE, S5, read, release, TARGET, RESIDUAL, OLD, close

PIN='83863114503aadc5f56e2c9a65440ed1df3a5fa2d2421099e95ac122763fd7d4'
CURRENT='73d4fd87f5c7b990378f8d67b7be2e6ad2ac160520566731000c45d476ca54d1'
LEDGER='02e03bca6318c0ef8923fbcc115df06b0520dc334e5a05a3dff5761ba14d9552'


def readback():
    start,*events,end=map(json.loads,read(HERE/'triple01.jsonl',PIN).splitlines())
    assert start['event']=='START' and start['ledger']==LEDGER and start['pins']==[*OLD,CURRENT]
    assert end==dict(event='SUCCESS',calls=0,books=62,inputs=9)
    read(HERE/'triple.py',start['code'])
    rows={}
    for v in events:
        assert v['calls']==0
        if v['event']=='BOOK':
            row=v['point'].copy()
            for field in ('net','xs','k','fee','rf',*TARGET):
                row[field]=D(row[field])
            assert row['id'] not in rows
            rows[row['id']]=row
    assert len(rows)==62 and len(events)==86
    return rows,[e for e in events if e['event']=='FRONT']


def front(rows,keys):
    dominated={b['id'] for a,b in permutations(rows,2)
               if min(a[k]-b[k] for k in keys)>=0 and max(a[k]-b[k] for k in keys)>0}
    vertices={}
    for r in rows:
        v=tuple(r[k] for k in keys)
        vertices.setdefault(v,set()).add(r['id'])
    assert all(not names&dominated or names<=dominated for names in vertices.values())
    return len(vertices),{frozenset(names) for names in vertices.values() if not names&dominated}


def verify(rows,records):
    seen=set()
    for rec in records:
        check=tuple(rec['rounds']),rec['family'],rec['scope']
        assert check not in seen
        seen.add(check)
        base=[q for q in rows.values() if q['round'] in rec['rounds'] and q['family']==rec['family']]
        if rec['scope']!='all':
            base=[q for q in base if q['buys']]
        if rec['scope']=='central':
            base=[q for q in base if q['name'].removeprefix('E_') in ('A','B','C','REF')]
        for tag,keys in [('goals',TARGET),('residual',RESIDUAL)]:
            n,sets=front(base,keys)
            cut=rec[tag]
            assert n==cut['different'] and len(base)==cut['rows']
            assert len(sets)==len(cut['front']) and sets==set(map(frozenset,cut['front']))
    assert len(seen)==24
    for family in ('day','shared'):
        all_active=[q for q in rows.values() if q['family']==family and q['buys']]
        for keys in (TARGET,RESIDUAL):
            _,full=front(all_active,keys)
            _,strict=front([q for q in all_active if q['strict_order']],keys)
            assert {x for line in full for x in line if not x.startswith('01/')}==set().union(*strict)
    for name in ('AI','E_AI'):
        a=rows['01/'+name]
        b=rows['02/'+name.replace('AI','P')]
        assert all(a[k]==b[k] for k in ('buys','net','xs','k','fee','rf','primary','target',*TARGET))


def effects(rows):
    for n,pin in enumerate([*OLD,CURRENT],1):
        tabs=release(n,pin)
        clock={(x['book'],x['part']):x for x in tabs['clock']}
        for k in 'ABC':
            p=rows[f'{n:02d}/{k}']
            ref=rows[f'{n:02d}/E_REF']
            z=rows[f'{n:02d}/E_{k}']
            assert z['buys']==ref['buys']+p['buys']
            close(z['net']-ref['net'],p['net'])
            if not p['buys']:
                assert n==1 and k!='A'
                continue
            assert all(z[f]<ref[f] for f in ('net','xs','k',*TARGET))
            year=sum(r['net']>0 for r in tabs['slices'] if r['book']==k and r['group']=='year')
            changes=[]
            for field in ('net','x','k'):
                vals=[(clock['E_'+k,u][field]-clock['E_REF',u][field])*100 for u in ('R1','R2')]
                assert max(vals)<0
                f='xs' if field=='x' else field
                close(sum(vals),z[f]-ref[f])
                changes.extend(vals)
            gross=p['net']+p['fee']
            yield [p['id'],p['buys'],year,gross,gross*D('1700.85')/p['buys'],p['fee'],p['net'],
                   *changes,*(z[f]-ref[f] for f in ('xs','k','dd','days'))]


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    rows,records=readback()
    verify(rows,records)
    items=list(effects(rows))
    assert len(items)==7
    for line in items:
        print(*line[:3],*(f'{v:.4f}' for v in line[3:]))
    print('PASS',len(rows),len(records)*2,len(items))
