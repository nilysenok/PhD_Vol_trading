"""One independently authorized extension. All inputs are sealed aggregate reports."""
import os
import shutil
import signal
import sys
import traceback
from pathlib import Path
from narrative07 import runner as n
from audit07.files import digest,read,pin,decode,B
from risk07 import holdings,units

ROOT=Path(__file__).resolve().parent
LIMIT=B
METHOD='9af2a2b2ce786df498f877ee0dffd86f7db798413b0a150fc48425c9c71b20b3'
PUB='0f734ffa2cfd2cdae43f0cb71baa6a964ed844fd64a8c6d576d4bf0365d84685'
REVIEW='7b3e62f9302ada7ebac85841e4e219a5eb622252f2f6259814cec46b905d4933'
TABLES='4f3b1c5642f74788fdcebcdd365a3f9213cc2e62b00dfcf2e55459438536928a'
LOG='021718fcbe813db11ca7901b6ef98e9c000f1731cf8c861c8b53864c6fda011f'
NAMES=('RISK','SHARED','NAMES','RANKS','UNIT_R','UNIT_R1','UNIT_R2')


def method():
    assert pin(n.method())==METHOD
    files=[*sorted(ROOT.glob('*.py')),ROOT/'METHOD.md']
    return dict(code={f.name:digest(f.read_bytes()) for f in files},prior=METHOD,
                publication=PUB,review=REVIEW,tables=TABLES,printed=LOG,limit=LIMIT,
                pages=list(NAMES),N=n.p.N)


def receipts():
    previous=n.method()
    assert pin(previous)==METHOD
    start,aside,end=map(decode,read(n.ROOT/'narrative01.jsonl',LOG).splitlines())
    assert [r['event'] for r in (start,aside,end)]==['START','CHECKED','SUCCESS']
    assert all(r['calls']==0 for r in (start,aside,end))
    assert start['method']==METHOD and start['num']=='01' and start['mode']=='R'
    assert pin(start['code'])==METHOD
    assert (start['publication'],start['review'],start['tables'])==(PUB,REVIEW,TABLES)
    ref,page=n.receipts(previous,PUB,REVIEW,TABLES)
    assert aside['input_sha']==ref['sha'] and aside['prior']==len(page['sha'])==9
    assert aside['tables']==44 and aside['rows']==46276 and len(end['pages'])==4
    return ref,page,end['pages']


def pages(t,sha):
    result={name+'.md':f(t) for name,f in zip(NAMES,(holdings.risk,holdings.shared,
                                                   holdings.names,holdings.ranks))}
    for part in ('R','R1','R2'):
        result['UNIT_'+part+'.md']=units.corrected(t,part,sha)
    return result


def output(data):
    assert set(data)=={k+'.md' for k in NAMES}
    assert all(1<=len(raw.splitlines())<=500 and units.WARNING.encode() in raw for raw in data.values())
    assert sum(map(len,data.values()))+8192*len(data)<=LIMIT
    assert all(not os.path.lexists(n.p.HOME/k) for k in data)
    result={}
    charge=0
    for name,value in data.items():
        path=n.p.HOME/name
        with path.open('xb') as f:
            assert f.write(value)==len(value)
            f.flush()
            os.fsync(f.fileno())
        charge+=max(len(value),path.stat().st_blocks*512)+4096
        sha=digest(value)
        assert charge<=LIMIT and read(path,sha)==value
        result[name]=dict(sha=sha,bytes=len(value),lines=len(value.splitlines()))
    return dict(charged=charge,pages=result)


def run(num,approval):
    if not __debug__ or num!='01' or n.p.HOME.resolve()!=n.p.HOME:
        raise ValueError('scope')
    frozen=method()
    if not n.p.valid(approval) or pin(frozen)!=approval:
        raise ValueError('method')
    journal=ROOT/'risk01.jsonl'
    with journal.open('x') as out:
        n.a.emit(out,'START',code=frozen,method=approval,mode='R',num=num)
        try:
            assert shutil.disk_usage(ROOT).free>(10*1024+64+1)*B
            ref,page,record=receipts()
            data,count=n.p.public(PUB)
            assert count==21082 and len(data)==44 and sum(map(len,data.values()))==46276
            n.validate(data,ref,page)
            saved=n.pages(data)
            assert {k:dict(sha=digest(v),bytes=len(v),lines=len(v.splitlines()))
                    for k,v in saved.items()}==record
            n.a.emit(out,'CHECKED',tables=44,rows=46276,prior=13,input_sha=ref['sha'])
            reports=pages(data,page['sha'])
            assert n.p.fingerprint(data)==ref['sha'] and method()==frozen
            assert receipts()==(ref,page,record)
            detail=output(reports)
            assert out.tell()<32768
        except BaseException as e:
            n.a.emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',
                     reason=repr(e)[:800],trace=traceback.format_exc()[-1200:])
            raise
        n.a.emit(out,'SUCCESS',**detail)
    print(digest(journal.read_bytes()),detail['charged'])


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
