"""One independent check over already released S5-06 summaries. No market imports."""
from datetime import datetime, timezone
from decimal import Decimal
import json
import os
import signal
import sys
import shutil

from audit06 import aggregate as a, paths
from audit06.aggregate import HERE, S5, TEMP, digest, read, decode

PREVIOUS='6f6e16c6a12a148ccf1cd6d84ac62d31408346d2c2bf7ea6c3ff1ac2ce9ff9e6'
METHOD='0028f062a923a95c33f588f3309c4e34b93573912c5628f7714ff7e576738f99'
TEST='b3f8228ebe5fe99784fa840ae865a18ccf38526c289f5ef229bf6106d3c6f6c3'
STUDY='a59e73598d6d46826c4e2b7ef4221ae4e8a423332de21add4de0e307472ade6b'
STUDY_TEST='11a0a0069db14ae3902a4cfff92e6ead75622d0d1cfc7575bf858432d56b8797'
COUNTER='c4e287c0fc97997f6783767fa6df2a70b6145aacce6dc17c46b949d6fde29eba'
HOME=S5/'report06'
B=2**20


def pins():
    result={k:digest((HERE/k).read_bytes()) for k in (
        'aggregate.py','public.py','paths.py','test_audit_s506.py','test_public_s506.py','UNITS.md')}
    assert result['aggregate.py']=='0e0ac7479fc0e9c6ebfa2a14165494f500066499c7c40fd087542b91c2cca77c'
    assert result['test_audit_s506.py']=='689eec25c4d16706f6c041ca2e33b6cd2a7d933e969b0eb4d044d586ab7e8522'
    return result


def emit(handle,event,**kwargs):
    row=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**kwargs)
    print(json.dumps(row,sort_keys=True,allow_nan=False),file=handle,flush=True)
    os.fsync(handle.fileno())


def fingerprint(data):
    def fallback(value):
        assert isinstance(value,Decimal)
        return {'decimal':str(value)}
    return digest(json.dumps(data,sort_keys=True,default=fallback,allow_nan=False).encode())


def audit(tables,n,mark):
    initial=fingerprint(tables)
    original=fingerprint(tables['adjustment'])
    isolated=paths.legacy_view(tables,n)
    paths.prove_view(tables,isolated)
    mark(original,fingerprint(isolated['adjustment']))
    details=paths.inspect(tables)
    summary=a.compare(isolated,'R' if n else 'replay')
    paths.prove_view(tables,isolated)
    assert fingerprint(tables)==initial
    return dict(detail=details,comparison=summary,input_sha=initial)


def check_synthetic(handle,pin):
    assert pin==PREVIOUS
    start,*records,end=map(decode,read(HERE/'synthetic01.jsonl',pin).splitlines())
    assert start['event']=='START' and start['publications']==a.FIX and end['event']=='SUCCESS'
    assert all(r['calls']==0 for r in [start,*records,end]) and len(records)==3
    previous=0
    for (mode,sha),ref in zip(a.FIX.items(),records):
        assert ref['mode']==mode and ref['event']=='PAIR'
        assert shutil.disk_usage(TEMP).free>(9*1024+256+64)*B
        t,previous=a.load(mode,sha,previous)
        result=audit(t,None,lambda x,y:emit(handle,'MASKS',mode=mode,original=x,legacy=y,
                                          fields=paths.TRIM,rows=6,N=None))
        assert all(ref[k]==v for k,v in result['comparison'].items())
        emit(handle,'PAIR',mode=mode,**result)
    assert previous==end['release']==7393280
    return 114


def approval(scope,raw):
    assert set(scope)==set('mode trial round N decision calls grant count audit method test'.split())
    assert scope['round']=='S506' and scope['mode']=='R' and scope['trial']=='01'
    assert scope['decision']=='GO' and type(scope['calls']) is int and scope['calls']==0
    assert scope['method']==METHOD and scope['test']==TEST
    count=decode(raw)
    assert count['event']=='PASS' and count['previous']==COUNTER
    assert count['current']==dict(S5=9743,S6=11235)
    assert type(scope['N']) is type(count['N']) is int
    assert count['N']==scope['N']==sum(count['current'].values())==20978
    assert all(type(k) is int for k in count['current'].values())
    q=count['publications']
    assert len(q)==2 and {r['role'] for r in q}=={'author','independent'}
    assert all(r['strategy']=='S5' and len(r['ids'])==26 and r['files']==348 for r in q)
    assert len({k for r in q for k in r['ids']})==52
    return count['N']


def public(sha):
    root=HOME/'published506_R_01'
    log=root.with_suffix('.jsonl')
    first,last=map(decode,read(log,sha).splitlines())
    scope=first['scope']
    assert first['event']=='START' and first['calls']==last['calls']==0 and last['event']=='SUCCESS'
    assert first['cap']==16*B and first['reserve']>=1024*B
    assert last['charged']==last['used']<=16*B and last['total']<=64*B
    assert last['graph']=='AGREE' and last['coordinates']==last['edge_changes']==0
    assert scope==decode(read(HOME/'release01.json',first['release']))
    n=approval(scope,read(S5.parent/'S506_COUNT_01.json',scope['count']))
    act=decode(read(S5/'study06/act01.json',scope['grant']))
    assert act['method']==STUDY and act['test']==STUDY_TEST and act['count']==scope['count']
    assert first['code']['study']==STUDY and first['code']['witness']==STUDY_TEST
    for name,pin in first['code']['modules'].items():
        assert '/' not in name
        read(S5/'release06'/name,pin)
    assert set(last['files'])==set(a.KEYS.split()) and len(last['files'])==38
    assert root.resolve()==root and {p.name for p in root.iterdir()}=={k+'.jsonl' for k in last['files']}
    tables={}
    for key,info in last['files'].items():
        raw=read(root/(key+'.jsonl'),info['sha'])
        header,*chunks=map(decode,raw.splitlines())
        columns=header['columns']
        assert len(columns)==len(set(columns)) and len(raw)==info['bytes'] and len(chunks)<=499
        assert all(part and all(len(r)==len(columns) for r in part) for part in chunks)
        tables[key]=[dict(zip(columns,r)) for c in chunks for r in c]
        assert len(tables[key])==info['rows']==header['rows']
    assert read(log,sha)
    return tables,n


def run(mode,num,sha):
    if not __debug__ or num!='01' or mode not in ('fixtures','R') or TEMP.resolve()!=TEMP:
        raise ValueError('scope')
    if mode=='fixtures':
        assert sha==PREVIOUS
    assert len(sha)==64 and all(v in '0123456789abcdef' for v in sha)
    frozen=pins()
    path=HERE/('review01.jsonl' if mode=='R' else 'public_fixtures_01.jsonl')
    with path.open('x') as out:
        emit(out,'START',code=frozen,mode=mode,num=num,pin=sha,inputs=a.FIX if mode=='fixtures' else None)
        try:
            if mode=='fixtures':
                files=check_synthetic(out,sha)
            else:
                assert shutil.disk_usage(TEMP).free>1024*B
                tables,n=public(sha)
                data=audit(tables,n,lambda x,y:emit(out,'MASKS',mode=mode,original=x,
                            legacy=y,fields=paths.TRIM,rows=6,N=n))
                files=len(tables)
                emit(out,'PAIR',mode=mode,**data)
            assert frozen==pins() and out.tell()<16384
        except BaseException as e:
            emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
            raise
        emit(out,'SUCCESS',files=files)
    print(digest(path.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
