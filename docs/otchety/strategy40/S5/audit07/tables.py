"""One audit receipt before rendering. Synthetic views are always memory-only."""
import os
import shutil
import signal
import sys

from audit07 import public as p
from audit07 import panels
from audit07.files import B,HERE,FIX,digest,pin,read,decode,TEMP

PUBLIC='c54ab681b8ed1d1e6db7e4202332b61f870743fd95d1834d21634e48dafd162a'
MAX_PAGES=2*B


def code():
    audit=p.sources()
    assert pin(audit)==PUBLIC
    return dict(audit=audit,render={k:digest((HERE/k).read_bytes()) for k in
                ('tables.py','panels.py','test_printed_panels_s507.py','TABLES.md')})


def validated(mode,sha,expected):
    fixture=mode=='fixtures'
    receipt=HERE/('public_fixtures_01.jsonl' if fixture else 'review01.jsonl')
    start,*records,end=map(decode,read(receipt,sha).splitlines())
    assert start['event']=='START' and end['event']=='SUCCESS' and start['num']=='01'
    assert start['mode']==mode and start['code']==expected['audit']
    assert all(r['calls']==0 for r in (start,*records,end))
    if fixture:
        assert start['pin']==p.PREVIOUS and start['inputs']==FIX
    else:
        assert p.valid(start['pin']) and p.valid(start['test'])
    keys=list(FIX) if fixture else ['R']
    assert end['files']==len(keys)*44 and len(records)==len(keys)*2
    checks={}
    for k,m,v in zip(keys,records[::2],records[1::2]):
        assert m['mode']==v['mode']==k and m['event']=='MASKS' and v['event']=='PAIR'
        assert m['fields']==p.MASKS and m['rows']==6 and m['N']==(None if fixture else p.N)
        assert m['original']==v['original'] and m['copy']==v['copy'] and m['dates']==v['dates']
        assert v['comparison']['tables']==44 and v['comparison']['masks']==6
        checks[k]=v
    return start['pin'],checks


def emit_pages(pages,write):
    size=sum(len(v) for v in pages.values())
    assert 0<size and size+8192*len(pages)<=MAX_PAGES
    names={f+'.md' for f in ('WINDOWS','TIMING','UPPER','TABLES','EXCHANGE','SUPPORT')}
    assert names<=set(pages) and all(f'MARGIN_{s}_1.md' in pages for s in panels.REG)
    assert all(k.endswith('.md') and '/' not in k and len(v.splitlines())<=500 for k,v in pages.items())
    details=dict(bytes=size,lines={k:len(v.splitlines()) for k,v in pages.items()},
                 sha={k:digest(v) for k,v in pages.items()},written=0)
    if write:
        assert all(not os.path.lexists(p.HOME/k) for k in pages)
        charged=0
        for name,value in pages.items():
            path=p.HOME/name
            with path.open('xb') as f:
                assert f.write(value)==len(value)
                f.flush()
                os.fsync(f.fileno())
            charged+=max(len(value),path.stat().st_blocks*512)+4096
            assert charged<=MAX_PAGES and read(path,details['sha'][name])==value
        details.update(written=len(pages),charged=charged)
    return details


def run(mode,num,sha):
    if not __debug__ or num!='01' or mode not in ('fixtures','R') or not p.valid(sha) or TEMP.resolve()!=TEMP:
        raise ValueError('scope or approval')
    frozen=code()
    log=HERE/('tables_'+mode+'_01.jsonl')
    with log.open('x') as out:
        p.a.emit(out,'START',code=frozen,method=pin(frozen),mode=mode,num=num,pin=sha,inputs=FIX if mode=='fixtures' else None)
        try:
            auth,checks=validated(mode,sha,frozen)
            prior=0
            for key,ref in checks.items():
                assert shutil.disk_usage(HERE).free>((9*1024+256 if mode=='fixtures' else 10*1024)+64)*B
                if mode=='fixtures':
                    t,prior=p.a.load(key,FIX[key],prior)
                    n=None
                else:
                    t,n=p.public(auth)
                assert ref['sha']==p.fingerprint(t) and ref['original']==p.originals(t)
                assert ref['dates']==p.audit_masks(t,n)
                pages=panels.build(t)
                assert p.fingerprint(t)==ref['sha'] and frozen==code()
                detail=emit_pages(pages,mode=='R')
                p.a.emit(out,'PRINT',case=key,original=ref['sha'],**detail)
            assert mode=='R' or prior==1695744
            assert frozen==code() and validated(mode,sha,frozen)==(auth,checks) and out.tell()<32768
        except BaseException as e:
            p.a.emit(out,'INTERRUPTED' if isinstance(e,KeyboardInterrupt) else 'ERROR',reason=repr(e)[:800])
            raise
        p.a.emit(out,'SUCCESS',cases=len(checks))
    print(digest(log.read_bytes()))


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
