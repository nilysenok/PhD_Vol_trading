"""One reproducible post-registration reading of nine authorised reports, with no market imports."""
import csv
from datetime import datetime,timezone
from decimal import Decimal as D
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import traceback
from audit06 import cross as c

HERE=Path(__file__).resolve().parent
S5=HERE.parent
ACTS={4:('9f09626e7',20796,'15c8fb009ee89019dcc5ea14209c516deb89de6f24b0d1bcb5b9b6ca6f632124'),
      5:('106b57b1c',20888,'1e5e04d367e5ef1014786972cbf4b41abc505ef2ff57ed8e8f5d30cc14e24104'),
      6:('324236e1c',20978,'f8685f5ecf8946270e1685211fc70c88d5f53dd54cbc14baeb8df53e96a05d0a')}
ORIGINAL='335be1bc09498d5bb0c1477502a9cb00538e14491ce440d87b1bf64bc55525bb'
PLAN='616aed8ebe549abaa36ac6bcc8b83954b9da241795ad89effa810d081b4bccc5'
KEYS=('scores','clock','slices')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def read(file,commit,pin):
    assert file.resolve(strict=True)==file and file.is_file() and file.stat().st_nlink==1
    key='docs/otchety/strategy40/S5/'+file.relative_to(S5).as_posix()
    raw=subprocess.check_output(['git','show',commit+':'+key],cwd=S5)
    assert sha(raw)==pin and raw==file.read_bytes(),key
    return raw


def code():
    pins={}
    for name in ('cross.py','triple.py','TRIPLE.md','test_cross_s506.py'):
        f=HERE/name
        pins[name]=sha(read(f,'HEAD',sha(f.read_bytes())))
    return pins


def registered(pin):
    b=read(S5/'RESULTS.csv','HEAD',pin)
    assert sha(b[:b.rfind(b'\n',0,len(b)-1)+1])==ORIGINAL and b.endswith(b'\n')
    rows=list(csv.DictReader(io.StringIO(b.decode()),strict=True))
    assert len(rows)==6 and rows[-1]['round']=='6' and rows[-1]['decision']=='REJECT'
    assert all(r['plan_sha256']==PLAN for r in rows)
    last=rows[-1]
    assert last['report']=='report06/REPORT.md' and last['verification']=='report06/VERIFY.md'
    return {f:last[f+'_sha256'] for f in ('report','verification')}


def snapshot(n):
    rev,total,pin=ACTS[n]
    stem=S5/f'report0{n}'/f'published50{n}_R_01'
    f,g=map(json.loads,read(stem.with_suffix('.jsonl'),rev,pin).splitlines())
    assert f['event']=='START' and g['event']=='SUCCESS' and f['calls']==g['calls']==0
    assert f['scope']['mode']=='R' and f['scope']['N']==total and g['graph']=='AGREE'
    return {k:g['files'][k] for k in KEYS}


def decode(raw,item):
    assert sha(raw)==item['sha'] and len(raw)==item['bytes']
    header,*chunks=[json.loads(line,parse_float=D) for line in raw.splitlines()]
    fields=header['columns']
    assert len(fields)==len(set(fields)) and header['rows']==item['rows']>0
    assert all(1<=len(c)<=max(16,math.ceil(item['rows']/499)) and all(len(r)==len(fields) for r in c)
               for c in chunks)
    rows=[dict(zip(fields,x)) for c in chunks for x in c]
    assert len(rows)==item['rows']
    return rows


def data(n,pins):
    assert set(pins)==set(KEYS)
    stem=S5/f'report0{n}'/f'published50{n}_R_01'
    return {k:decode(read(stem/(k+'.jsonl'),ACTS[n][0],pins[k]['sha']),pins[k]) for k in KEYS}


def emit(out,event,**kwargs):
    row=dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**kwargs)
    print(json.dumps(row,sort_keys=True,allow_nan=False,default=str),file=out,flush=True)
    os.fsync(out.fileno())


def run(num,ledger):
    if not __debug__ or num!='01' or not re.fullmatch('[a-f0-9]{64}',ledger):
        raise ValueError('only the registered sixth round')
    context=code()
    receipt=registered(ledger)
    log=HERE/'triple01.jsonl'
    with log.open('x') as out:
        emit(out,'START',code=context,ledger=ledger,sources=ACTS,keys=KEYS,registered=receipt)
        try:
            assert shutil.disk_usage(HERE).free>12*1024**3+2**20
            reports={n:snapshot(n) for n in ACTS}
            emit(out,'PINS',inputs=reports)
            points=[]
            worst=D(0)
            checks=0
            def check(a,b):
                nonlocal worst,checks
                diff=abs(D(a)-D(b))
                assert diff<D('2e-12'),(str(a),str(b))
                worst=max(worst,diff)
                checks+=1
            for n,pins in reports.items():
                rows=c.aggregate(n,data(n,pins),check)
                pairs=list(c.compare(n,rows,check))
                assert len(rows)==26 and len(pairs)==54+18*(n==5)
                for q in rows.values():
                    emit(out,'BOOK',**q)
                for q in pairs:
                    emit(out,'PAIR',**q)
                points.extend(rows.values())
            assert len(points)==78 and code()==context and registered(ledger)==receipt
            assert reports=={n:snapshot(n) for n in ACTS}
            overview=c.overview(points)
            assert out.tell()<2**20-32768
        except BaseException as e:
            emit(out,'STOP',reason=repr(e)[:250],at=[(v.name,v.lineno) for v in traceback.extract_tb(e.__traceback__)])
            raise
        emit(out,'SUCCESS',checks=checks,worst=worst,books=78,pairs=180,**overview)
    print(sha(log.read_bytes()),checks,worst)


if __name__=='__main__':
    signal.signal(signal.SIGTERM,signal.default_int_handler)
    run(*sys.argv[1:])
