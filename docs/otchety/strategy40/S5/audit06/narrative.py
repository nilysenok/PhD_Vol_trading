"""One external receipt, one read of the accepted release, independent summary calculations."""
from decimal import Decimal as D
import os
import signal
import shutil
import sys
import traceback
from audit06 import public as p, aggregate as a, tables as b, evidence as e

RELEASE='f8685f5ecf8946270e1685211fc70c88d5f53dd54cbc14baeb8df53e96a05d0a'
REVIEW='700eb6506ba1ceef63236fbb41b132209a00424af887ad57ff02da0eec3eb180'
PRINT='310c977ce2b7ee3a2a8de14ff3dcd1427711484a1f597992e48ec5d7778d2ca4'
NAMES=('RISK','CHANGES','PATH','MATCH','READINESS')
B=2**20


def versions():
    return dict(p.pins(),**{k:a.digest((a.HERE/k).read_bytes()) for k in
                           ('tables.py','narrative.py','evidence.py','test_evidence_s506.py')})


def receipts():
    pin,checks=b.authenticated('R',REVIEW)
    assert pin==RELEASE
    start,details,end=map(a.decode,a.read(a.HERE/'tables_R_01.jsonl',PRINT).splitlines())
    assert all(v['calls']==0 for v in [start,details,end])
    assert start['event']=='START' and start['mode']=='R' and start['num']=='01'
    assert start['pin']==REVIEW and start['code']['audit']==p.pins()
    assert start['code']['printer']==versions()['tables.py']
    assert end['event']=='SUCCESS' and details['event']=='PRINT' and details['case']=='R'
    assert set(details['sha'])=={'SUPPORT.md','TABLES.md','PAIRS.md'}
    for name,pin in details['sha'].items():
        a.read(p.HOME/name,pin)
    return checks['R']['input_sha'],details['sha']


def render(t,n):
    checks=0
    peak=D(0)
    def near(left,right):
        nonlocal checks,peak
        gap=abs(D(left)-D(right))
        assert gap<D('2e-12'),(left,right)
        checks+=1
        peak=max(peak,gap)
    pages=(e.concentration(t,n,near),e.removed(t,near),e.path(t,near),
           e.matching(t,near),e.readiness(t,near))
    assert len(pages)==len(NAMES)
    return {name+'.md':doc for name,doc in zip(NAMES,pages)},checks,peak


def run(num,sha):
    if not __debug__ or num!='01' or sha!=PRINT or p.HOME.resolve()!=p.HOME:
        raise ValueError('only the signed aggregate release and its audits')
    codes=versions()
    log=a.HERE/'narrative_R_01.jsonl'
    with log.open('x') as out:
        p.emit(out,'START',code=codes,mode='R',num=num,publication=RELEASE,
               review=REVIEW,tables=PRINT,names=NAMES)
        try:
            assert shutil.disk_usage(p.HOME).free>10*1024*B+B
            frozen=receipts()
            t,n=p.public(RELEASE)
            assert p.fingerprint(t)==frozen[0] and n==20978
            pages,result=b.build(t)
            assert result['sha']==frozen[1] and len(pages)==3
            p.emit(out,'SCHEMA',sha=frozen[0],verified=result['sha'],files=len(t),
                   rows=sum(map(len,t.values())),N=n)
            created,checks,peak=render(t,n)
            assert sum(map(len,created.values()))<B
            assert p.fingerprint(t)==frozen[0] and versions()==codes
            assert all(not os.path.lexists(p.HOME/f) for f in created)
            for name,data in created.items():
                with (p.HOME/name).open('xb') as f:
                    assert f.write(data)==len(data)
                    f.flush()
                    os.fsync(f.fileno())
                a.read(p.HOME/name,a.digest(data))
            assert receipts()==frozen and versions()==codes
            assert a.read(p.HOME/'published506_R_01.jsonl',RELEASE)
        except BaseException as err:
            p.emit(out,'INTERRUPTED' if isinstance(err,KeyboardInterrupt) else 'ERROR',
                   reason=repr(err)[:300],at=[(v.name,v.lineno) for v in traceback.extract_tb(err.__traceback__)])
            raise
        p.emit(out,'SUCCESS',sha={k:a.digest(b) for k,b in created.items()},
               lines={k:len(b.splitlines()) for k,b in created.items()},checks=checks,
               maximum=str(peak),masks=[128,16])
    print(a.digest(log.read_bytes()),checks,peak)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
