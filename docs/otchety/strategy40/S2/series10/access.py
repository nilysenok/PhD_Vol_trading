"""One process, one bounded clock per declared family, one live signed START."""
from contextlib import contextmanager
import csv
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from k12dev import HERE,TEMP,INPUTS,START,END,WARMUP,UPPER,sha
from market import INDEX,DIGEST
from rules65 import EVENT,EVENT_SHA
from .registry import FOLDER,sheet,rows

SRC=HERE.parent/'science/sources'
PINS={'PLAN.csv':'d59ab0d8122d34abafaef2b60c7631940843ae9c0f924c259867e6a7fd473d5f',
      'EVIDENCE.csv':'0cc63b375a97e7badfa74677a1a96e30e951fc5c2a20b2bf2a1d5d355300ae3a',
      'SPECS.json':'96211b7049078c095177185f2cc33631036cc71c86cc442043241e9d793bd6a9',
      '../../science/sources/external_clock.py':'3ab2f7e6ac301d909494f0ec41ad780e89a18b2558d79fd4522c6944247ea148'}
REF=TEMP/'calendar02a'/'reference.npz'
DEVELOPMENT={**INPUTS,INDEX:DIGEST,EVENT:EVENT_SHA,
             REF:'a4487c7e2b3bf323772ad04223bd67bdfecdbf1944e4c43bd923246eeca2b043'}
CALENDAR=dict(warmup=WARMUP,start=START,end=END,upper=UPPER,external='2015-01-01',zone='Europe/Moscow')
LOG=FOLDER/'journal.jsonl'


def require(ok):
    if not ok:
        raise ValueError('inactive or inconsistent S2 development attempt')


def clock_for(n):
    require(__debug__ and 418<=n<=457)
    require(CALENDAR==dict(warmup='2014-06-02',start='2015-03-27',end='2021-12-30',
                           upper='2021-12-31',external='2015-01-01',zone='Europe/Moscow'))
    require(all(sha(FOLDER/f)==pin for f,pin in PINS.items()))
    if str(SRC) not in sys.path:
        sys.path.insert(0,str(SRC))
    import external_clock as clock
    require(Path(clock.__file__).resolve()==SRC/'external_clock.py')
    with (FOLDER/'EVIDENCE.csv').open() as f:
        row,=[r for r in csv.DictReader(f) if int(r['number'])==n]
    require(int(row['round'])==n-417 and row['plan_sha256']==PINS['PLAN.csv'])
    spec=json.loads((FOLDER/'SPECS.json').read_text())
    require(spec['start']==CALENDAR['external'] and spec['end']==END)
    require(spec['module']==sha(SRC/'external_clock.py'))
    families=() if row['family']=='none' else row['family'].split('+')
    pins={family:clock.spec(family) for family in families}
    require(all(spec['sources'][k]==v for k,v in pins.items()))
    return clock,pins


def signatures(files):
    return {f:sha(FOLDER/f) for f in files}


def sources(n):
    # Include every imported S2 code dependency, including transitive older modules.
    files=set(PINS)|{'PROTOCOL.md','ANALYSIS.md','EXTERNAL.md','PLAN.md','VIEWS.md',
        '../series06/publish.py','../publish_s2.py','DESIGN.md','BEFORE.md','BEFORE.json',f'CARD{n}.md',f'VIEWS{n}.csv',f'ACCESS{n}.md',
        '../../science/sources/conditional.py','../../science/sources/CLOCK.md',
        '../../science/sources/SCREEN.md','../../science/sources/CONDITIONAL.md'}
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path and str(path).startswith(str(HERE)+'/') and str(path).endswith('.py'):
            files.add(os.path.relpath(path,FOLDER))
    files.update(x.name for x in FOLDER.glob('*.py'))
    files.update('../series%02d/PROTOCOL.md'%i for i in range(2,10))
    files.add('../PROTOCOL.md')
    return sorted(files)


def active(log,record,hashes):
    require(os.getpid()==record['pid'] and record['state']=='START')
    require(record['role'] in ('screen','run','audit') and record['calendar']==CALENDAR)
    require(json.loads(log.read_text().splitlines()[-1])==record)
    require(hashes()==record['code'])


def stamp(log):
    s=log.stat()
    return s.st_ino,s.st_size,s.st_mtime_ns


def obtain(clock,log,record,hashes):
    active(log,record,hashes)
    views={}
    for family,pins in record['external'].items():
        calls=[]
        def gate(manifest):
            active(log,record,hashes)
            require(clock.spec(family)==pins==manifest and len(calls)<2)
            calls.append(True)
            return True
        read=clock.load(family,gate)
        require(len(calls)==2)
        def bind(reader,start):
            def checked(day,*args,**kw):
                require(os.getpid()==record['pid'] and stamp(log)==start)
                return reader(day,*args,**kw)
            return checked
        views[family]=bind(read,stamp(log))
    return views


def completed(log,n,role,name=None):
    records=list(map(json.loads,log.read_text().splitlines()))
    starts={r['id']:r for r in records if r['state']=='START' and
            r['number']==n and r['role']==role and (name is None or r['id']==name)}
    ok=[r for r in records if r['state']=='COMPLETE' and r['id'] in starts]
    require(bool(ok))
    last=ok[-1]
    return starts[last['id']],last


def append(log,name,state,**data):
    record=dict(id=name,state=state,utc=datetime.now(timezone.utc).isoformat(),**data)
    with log.open('a') as f:
        print(json.dumps(record,ensure_ascii=False,sort_keys=True),file=f)
        f.flush()
        os.fsync(f.fileno())
    return record


@contextmanager
def attempt(n,role,name,run=None):
    require(__debug__ and role in ('screen','run','audit') and (role=='audit')==(run is not None))
    require(re.fullmatch('[a-z]+%d[a-z0-9]+'%n,name) is not None)
    clock,pins=clock_for(n)
    files=sources(n)
    require((FOLDER/f'VIEWS{n}.csv').read_text()==sheet(n))
    require(subprocess.run(['git','ls-files','--error-unmatch','--',*files],cwd=FOLDER,
                           stdout=subprocess.DEVNULL).returncode==0)
    require(subprocess.run(['git','diff','--quiet','HEAD','--',*files],cwd=FOLDER).returncode==0)
    idx=FOLDER/'RESULTS.csv'
    with idx.open() if idx.exists() else open(os.devnull) as f:
        require(len(list(csv.DictReader(f)))==n-418)
    prior={}
    for origin in (('screen',) if role!='screen' else ())+(('run',) if run else ()):
        src,last=completed(LOG,n,origin,run if origin=='run' else None)
        require(src['external']==pins and src['calendar']==CALENDAR)
        common=set(files)&set(src['code'])
        require(all(sha(FOLDER/k)==src['code'][k] for k in common if not k.endswith('.py')))
        prior[origin]=dict(id=src['id'],output=last['output'])
    if LOG.exists():
        records=list(map(json.loads,LOG.read_text().splitlines()))
        require(all(r['id']!=name for r in records) and records[-1]['state']!='START')
    dest=TEMP/name
    require(dest.parent==TEMP and TEMP.resolve()==TEMP)
    dest.mkdir()
    def hashes():
        return signatures(files)
    fields=dict(number=n,role=role,calendar=CALENDAR,external=pins,command=sys.argv[1:],
        pid=os.getpid(),views=len(rows(n)),inputs={p.name:h for p,h in DEVELOPMENT.items()},
        prior=prior,code=hashes())
    record=append(LOG,name,'START',**fields)
    try:
        active(LOG,record,hashes)
        for path,digest in DEVELOPMENT.items():
            require(path.resolve(strict=True)==path and sha(path)==digest)
        for dep in prior.values():
            for f,pin in dep['output'].items():
                require(sha(TEMP/dep['id']/f)==pin)
        views=obtain(clock,LOG,record,hashes)
        yield dest,views,{k:TEMP[r['id']] for k,r in prior.items()}
        active(LOG,record,hashes)
        append(LOG,name,'COMPLETE',output={f.name:sha(f) for f in sorted(dest.iterdir())})
    except BaseException as e:
        append(LOG,name,'ERROR',error=repr(e)[:300])
        raise
