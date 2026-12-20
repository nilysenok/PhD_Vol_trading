"""One reviewed read of the aggregate release. Reproduce earlier signatures in memory."""
import os
import signal
import shutil
import sys
import traceback
from pathlib import Path
from risk07 import runner as prior
from narrative07 import runner as n
from audit07.files import B,decode,digest,pin,read
from shape07.profiles import pages,NAMES,WARNING

ROOT=Path(__file__).resolve().parent
LIMIT=B
METHOD='3d272de656b663eaf05582f986723a1e7f9cfa8f23cca0293911660435c20dc0'
PREVIOUS='a444cf2482c3cc15c90be665fdbc3bc4fbedea60a1672c06cce6305cebe42a0c'


def method():
    assert pin(prior.method())==METHOD
    files=[*sorted(ROOT.glob('*.py')),ROOT/'METHOD.md']
    return dict(code={f.name:digest(f.read_bytes()) for f in files},prior=METHOD,
                publication=prior.PUB,review=prior.REVIEW,tables=prior.TABLES,printed=prior.LOG,
                supplement=PREVIOUS,limit=LIMIT,pages=list(NAMES),N=n.p.N)


def receipts():
    a,b,c=map(decode,read(prior.ROOT/'risk01.jsonl',PREVIOUS).splitlines())
    assert [r['event'] for r in (a,b,c)]==['START','CHECKED','SUCCESS']
    assert all(r['calls']==0 for r in (a,b,c))
    assert a['method']==METHOD and a['num']=='01' and a['mode']=='R' and pin(a['code'])==METHOD
    ref,page,record=prior.receipts()
    assert b['input_sha']==ref['sha'] and b['prior']==13
    assert b['tables']==44 and b['rows']==46276 and len(c['pages'])==7
    return ref,page,record,c['pages']


def compare(saved,expected):
    assert {k:dict(sha=digest(v),bytes=len(v),lines=len(v.splitlines()))
            for k,v in saved.items()}==expected


def output(data):
    assert set(data)=={k+'.md' for k in NAMES}
    assert all(1<=len(raw.splitlines())<=500 and WARNING.encode() in raw for raw in data.values())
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
    journal=ROOT/'shape01.jsonl'
    with journal.open('x') as out:
        n.a.emit(out,'START',code=frozen,method=approval,mode='R',num=num)
        try:
            assert shutil.disk_usage(ROOT).free>(10*1024+64+1)*B
            ref,page,record,risk=receipts()
            data,count=n.p.public(prior.PUB)
            assert count==21082 and len(data)==44 and sum(map(len,data.values()))==46276
            n.validate(data,ref,page)
            compare(n.pages(data),record)
            compare(prior.pages(data,page['sha']),risk)
            n.a.emit(out,'CHECKED',tables=44,rows=46276,prior=20,input_sha=ref['sha'])
            reports=pages(data)
            assert n.p.fingerprint(data)==ref['sha'] and method()==frozen
            assert receipts()==(ref,page,record,risk)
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
