"""Audit the sealed S5-07 aggregates without market imports or trading callbacks."""
from copy import deepcopy
from decimal import Decimal as D
import json
import re
import shutil
import signal
import sys

from audit07 import aggregate as a
from audit07.files import HERE, S5, TEMP, B, FIX, INPUT, KEYS, METHOD, decode, digest, pin, read, unpack

PREVIOUS='753f0e24f15c61bd7ced76e9e3ea3b4691c4ebb6e93d33205cbde7ec5fddd951'
CHECKER='0ab103ad31b9231f6bc2e70cedd330593d63d47f4845f85e60bec039553553a9'
ISSUE='206ba816f65b79e41bbdc47fd5175686be667b5d760a9c2f8847a51b518c224f'
STUDY='0ca360b1006ffdf53a5080c17d3230563ed6e60f06bbfba13c43134f523b1222'
TEST='1de8db02abadb3fb132d580851f7e2a1c4d58960a56a36bbd3e9ff7544768964'
COUNT='51a2193543e01a2a39e7126892995b17299f7c72adf3b9989a66fcf511b3c1df'
PROOF='e8ddbfb9ce531502ec62de348f98395a052741fa8e903e7f5f1717e20d43996c'
HOME=S5/'report07'
MASKS={'adjustment':['N','search','binary'],'maxT':['attempts','guard']}
N=21082


def valid(value):
    return type(value) is str and bool(re.fullmatch('[a-f0-9]{64}',value))


def sources():
    base=a.sources()
    assert pin(base)==CHECKER
    return dict(base=base,own={k:digest((HERE/k).read_bytes()) for k in
                ('public.py','test_public_s507.py','PUBLIC.md')},previous=PREVIOUS,
                issue=ISSUE,study=STUDY,witness=TEST,proof=PROOF,previous_count=COUNT)


def fingerprint(value):
    def fallback(x):
        assert isinstance(x,D) and x.is_finite()
        return {'decimal':str(x)}
    return digest(json.dumps(value,default=fallback,sort_keys=False,allow_nan=False).encode())


def originals(t):
    return {k:fingerprint(t[k]) for k in MASKS}


def audit_masks(t,n):
    assert n is None or type(n) is int and n==N
    left,right=[a.group(t[k],'book masks') for k in MASKS]
    assert set(left)==set(right)=={(k,x) for k in a.FAMILY for x in (16,128)}
    for key,q in left.items():
        v=right[key]
        for field in ('masks','n','nmax'):
            assert type(q[field]) is type(v[field]) is int and q[field]==v[field]
        size=q['masks']
        assert 1<=q['n']<=q['nmax']<=size and q['holm']==v['holm'] and q['observed']==v['observed']
        if n is None:
            assert all(q[k] is None for k in MASKS['adjustment'])
            assert v['attempts'] is v['guard'] is None
        else:
            assert type(q['N']) is type(v['attempts']) is int and q['N']==v['attempts']==n
            assert type(q['binary']) is int and 1<=q['binary']<=64
            assert 2**(q['binary']-1)<20*n<=2**q['binary']
            assert type(v['guard']) is type(q['search']) is D
            assert v['guard']==q['search']==min(D(1),D(n*q['n'])/size)
    def same(x,y):
        assert abs(D(x)-D(y))<D('2e-12')
    slices=a.group(t['slices'],'book group label')
    a.masks(t,slices,same,n)
    # The denominator counts financial dates, including dates with zero net.
    counts=[]
    for k in (*a.FAMILY,*a.FAMILY.values()):
        rows=[slices[k,'year',str(y)] for y in range(2015,2022)]
        values=[r['dates'] for r in rows]
        assert all(type(u) is int and u>0 for u in values)
        assert not counts or values==counts
        counts=values
        for r,sub in [('R1',rows[:4]),('R2',rows[4:]),('R',rows)]:
            v=slices[k,'total' if r=='R' else 'part',r]
            assert v['dates']==sum(x['dates'] for x in sub)
            same(v['net'],sum(x['net'] for x in sub))
    return counts


def prove(t,copy):
    assert list(t)==list(copy)
    for k in t:
        if k not in MASKS:
            assert t[k] is copy[k]
            continue
        assert t[k] is not copy[k] and len(t[k])==len(copy[k])==6
        for r,v in zip(t[k],copy[k]):
            assert r is not v and list(r)==list(v) and set(MASKS[k])<=set(v)
            for field in r:
                if field in MASKS[k]:
                    assert v[field] is None
                else:
                    assert type(v[field]) is type(r[field]) and fingerprint(v[field])==fingerprint(r[field])


def audit(t,n,mode,mark):
    assert (mode=='R' and n==N) or (mode in FIX and n is None)
    initial=fingerprint(t)
    raw=originals(t)
    counts=audit_masks(t,n)
    view=dict(t)
    for k,fields in MASKS.items():
        view[k]=deepcopy(t[k])
        for row in view[k]:
            for field in fields:
                row[field]=None
    prove(t,view)
    legacy=originals(view)
    mark(raw,legacy,counts)
    result=a.compare(view,mode)
    prove(t,view)
    assert legacy==originals(view) and raw==originals(t) and initial==fingerprint(t)
    return dict(comparison=result,sha=initial,original=raw,copy=legacy,dates=counts)


def approval(scope,count,act,method):
    assert set(scope)==set('mode trial round N decision calls grant count audit method test'.split())
    assert (scope['mode'],scope['trial'],scope['round'],scope['decision'])==('R','01','S507','GO')
    assert all(valid(scope[k]) for k in ('grant','count','audit','method','test'))
    assert type(scope['calls']) is int and scope['calls']==0
    assert scope['method']==ISSUE==pin(method)
    assert method['study']==STUDY and method['witness']==TEST and method['publications']==FIX
    assert method['analyses']==INPUT and pin(method['report'])==METHOD
    assert act['round']=='S507' and act['mode']=='R' and act['attempt']==act['audit']=='01'
    assert act['proof']==PROOF and act['calls']==0 and act['approval']=='GO'
    assert act['count']==scope['count'] and act['method']==STUDY and act['test']==TEST
    assert act['witness']==dict(version={k:'01' for k in INPUT},**INPUT)
    assert count['event']=='PASS' and count['previous']==COUNT
    assert count['current']==dict(S5=9795,S6=11287)
    assert all(type(v) is int for v in count['current'].values())
    assert type(count['N']) is type(scope['N']) is int
    assert sum(count['current'].values())==scope['N']==count['N']==N
    records=count['publications']
    assert len(records)==2 and {r['role'] for r in records}=={'author','independent'}
    assert len({r['run'] for r in records})==2 and len({k for r in records for k in r['ids']})==52
    for r in records:
        assert r['strategy']=='S5' and r['files']==348 and len(r['ids'])==26 and r['proof']==PROOF
        for k,f in [('grant','grants'),('receipt','runs')]:
            assert valid(r[k]) and r[k]==act[f][r['role']]
    return count['N']


def public(sha):
    root=HOME/'published507_R_01'
    log=root.with_suffix('.jsonl')
    first,end=map(decode,read(log,sha).splitlines())
    assert first['event']=='START' and end['event']=='SUCCESS' and first['calls']==end['calls']==0
    assert first['cap']==16*B and first['reserve']==10*1024*B
    assert end['graph']=='AGREE' and end['edge_changes']==end['coordinates']==0
    assert 0<end['used']==end['charged']<=16*B and 0<end['total']-end['used']<=48*B
    scope=decode(read(HOME/'release01.json',first['release']))
    assert scope==first['scope']
    count=decode(read(S5.parent/'S507_COUNT_01.json',scope['count']))
    act=decode(read(S5/'study07/act01.json',scope['grant']))
    n=approval(scope,count,act,first['code'])
    assert set(end['files'])==set(KEYS) and root.resolve(strict=True)==root
    assert {p.name for p in root.iterdir()}=={k+'.jsonl.gz' for k in KEYS}
    blobs={}
    total=65536
    for k,info in end['files'].items():
        f=root/(k+'.jsonl.gz')
        assert type(info['bytes']) is int and 0<info['bytes']==f.stat().st_size<=16*B
        blobs[k]=read(f,info['sha'])
        total+=max(len(blobs[k]),f.stat().st_blocks*512)+4096
    assert total==end['charged']
    t={k:unpack(blobs[k],item) for k,item in end['files'].items()}
    assert len(t)==44 and read(log,sha)
    for k,info in end['files'].items():
        assert blobs[k]==read(root/(k+'.jsonl.gz'),info['sha'])
    return t,n


def marker(out,mode,n):
    def mark(raw,legacy,counts):
        a.emit(out,'MASKS',mode=mode,original=raw,copy=legacy,fields=MASKS,N=n,rows=6,dates=counts)
    return mark


def fixtures(out):
    start,*records,end=map(decode,read(HERE/'synthetic01.jsonl',PREVIOUS).splitlines())
    assert start['event']=='START' and start['publications']==FIX and start['studies']==INPUT
    assert start['method']==CHECKER==pin(start['modules']) and start['release']==METHOD
    assert all(x['calls']==0 for x in (start,*records,end)) and end['event']=='SUCCESS'
    assert len(records)==3 and end['files']==132 and end['total']==10264576
    prior=0
    for (mode,sha),ref in zip(FIX.items(),records):
        assert ref['mode']==mode and ref['event']=='PAIR'
        assert shutil.disk_usage(TEMP).free>(9*1024+256+64)*B
        t,prior=a.load(mode,sha,prior)
        result=audit(t,None,mode,marker(out,mode,None))
        assert all(ref[k]==val for k,val in result['comparison'].items())
        a.emit(out,'PAIR',mode=mode,**result)
    assert prior==end['used']==1695744
    return 132


def validate_test(sha,modules):
    first,*items,end=map(decode,read(HERE/'public_fixtures_01.jsonl',sha).splitlines())
    assert first['event']=='START' and first['code']==modules and first['mode']=='fixtures'
    assert first['num']=='01' and first['pin']==PREVIOUS and first['inputs']==FIX
    assert all(x['calls']==0 for x in (first,*items,end))
    assert end['event']=='SUCCESS' and end['files']==132 and len(items)==6
    for mode,m,p in zip(FIX,items[::2],items[1::2]):
        assert m['event']=='MASKS' and p['event']=='PAIR' and m['mode']==p['mode']==mode
        assert m['original']==p['original']==p['copy']==m['copy'] and m['fields']==MASKS
        assert m['N'] is None and m['rows']==6 and len(m['dates'])==7


def run(mode,num,sha,test=None):
    if not __debug__ or num!='01' or TEMP.resolve()!=TEMP or not valid(sha):
        raise ValueError('scope or signature')
    if not ((mode=='fixtures' and sha==PREVIOUS and test is None) or (mode=='R' and valid(test))):
        raise ValueError('mode or witness')
    before=sources()
    journal=HERE/('review01.jsonl' if mode=='R' else 'public_fixtures_01.jsonl')
    with journal.open('x') as out:
        a.emit(out,'START',code=before,mode=mode,num=num,pin=sha,test=test,inputs=FIX if mode=='fixtures' else None)
        try:
            if mode=='fixtures':
                files=fixtures(out)
            else:
                assert shutil.disk_usage(TEMP).free>(10*1024+64)*B
                validate_test(test,before)
                tables,n=public(sha)
                result=audit(tables,n,mode,marker(out,mode,n))
                files=len(tables)
                a.emit(out,'PAIR',mode=mode,**result)
            assert before==sources() and out.tell()<32768
        except BaseException as e:
            a.emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
            raise
        a.emit(out,'SUCCESS',files=files)
    print(digest(journal.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
