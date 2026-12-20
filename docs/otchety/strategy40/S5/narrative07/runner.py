"""One release, its two audits, and signed derived pages. No trading calls."""
import os
import signal
import shutil
import sys
import traceback
from pathlib import Path
from narrative07 import masks,money,omissions
from audit07 import tables as b,public as p,aggregate as a
from audit07.files import B,HERE,pin,digest,read,decode

ROOT=Path(__file__).resolve().parent
LIMIT=B
TABLES='9bba7796fb9162a245a3e706ccca046d970ebeeb7b68f227af94e5d0c3d43b4e'
TRIAL='88c2604fc54fb3ce3c83a1ee2b243bffadfe0929e6d945f3c81936f69f857095'
NAMES=('MASKS','LEAVE','INCOME','CAPACITY')


def method():
    refs=b.code()
    assert pin(refs)==TABLES and masks.N==p.N==21082
    code={v.name:digest(v.read_bytes()) for v in sorted(ROOT.glob('*.py'))}
    code['METHOD.md']=digest((ROOT/'METHOD.md').read_bytes())
    return dict(code=code,previous=refs,sample=TRIAL,pages=NAMES,limit=LIMIT,N=p.N)


def printed(records,frozen,review,ref):
    first,page,end=records
    assert [r['event'] for r in records]==['START','PRINT','SUCCESS']
    assert all(type(r['calls']) is int and r['calls']==0 for r in records)
    assert first['mode']=='R' and first['num']=='01' and first['pin']==review
    assert first['code']==frozen and first['method']==TABLES and first['inputs'] is None
    assert page['case']=='R' and page['original']==ref['sha'] and end['cases']==1
    assert len(page['sha'])==page['written'] and 0<page['charged']<=b.MAX_PAGES
    return page


def receipts(frozen,publication,review,tables):
    stamp,checks=b.validated('R',review,frozen['previous'])
    assert stamp==publication
    header=decode(read(HERE/'review01.jsonl',review).splitlines()[0])
    assert header['test']==TRIAL
    items=[decode(line) for line in read(HERE/'tables_R_01.jsonl',tables).splitlines()]
    ref=checks['R']
    return ref,printed(items,frozen['previous'],review,ref)


def validate(t,ref,page):
    assert set(t)==set(p.KEYS) and p.fingerprint(t)==ref['sha']
    assert p.originals(t)==ref['original'] and p.audit_masks(t,p.N)==ref['dates']
    previous=b.emit_pages(b.panels.build(t),False)
    assert all(page[k]==previous[k] for k in ('sha','lines','bytes'))


def pages(t):
    return {name+'.md':render(t) for name,render in zip(NAMES,
            (masks.report,omissions.report,money.report,money.capacity))}


def output(data):
    assert set(data)=={k+'.md' for k in NAMES}
    assert all(1<=len(raw.splitlines())<=500 for raw in data.values())
    assert sum(map(len,data.values()))+8192*len(data)<=LIMIT
    assert all(not os.path.lexists(p.HOME/k) for k in data)
    result={}
    charge=0
    for name,value in data.items():
        path=p.HOME/name
        with path.open('xb') as f:
            assert f.write(value)==len(value)
            f.flush()
            os.fsync(f.fileno())
        charge+=max(len(value),path.stat().st_blocks*512)+4096
        sha=digest(value)
        assert charge<=LIMIT and read(path,sha)==value
        result[name]=dict(sha=sha,bytes=len(value),lines=len(value.splitlines()))
    return dict(charged=charge,pages=result)


def run(num,approval,publication,review,tables):
    if not __debug__ or num!='01' or p.HOME.resolve()!=p.HOME:
        raise ValueError('scope')
    frozen=method()
    if not all(map(p.valid,(approval,publication,review,tables))) or pin(frozen)!=approval:
        raise ValueError('bindings')
    journal=ROOT/'narrative01.jsonl'
    with journal.open('x') as out:
        a.emit(out,'START',code=frozen,method=approval,mode='R',num=num,
               publication=publication,review=review,tables=tables)
        try:
            assert shutil.disk_usage(ROOT).free>(10*1024+64+1)*B
            ref,page=receipts(frozen,publication,review,tables)
            data,n=p.public(publication)
            assert n==p.N
            validate(data,ref,page)
            a.emit(out,'CHECKED',tables=len(data),rows=sum(map(len,data.values())),
                   prior=len(page['sha']),input_sha=ref['sha'])
            reports=pages(data)
            assert p.fingerprint(data)==ref['sha'] and method()==frozen
            assert receipts(frozen,publication,review,tables)==(ref,page)
            detail=output(reports)
            assert out.tell()<32768
        except BaseException as e:
            a.emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',
                   reason=repr(e)[:800],trace=traceback.format_exc()[-1200:])
            raise
        a.emit(out,'SUCCESS',**detail)
    print(digest(journal.read_bytes()),detail['charged'])


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
