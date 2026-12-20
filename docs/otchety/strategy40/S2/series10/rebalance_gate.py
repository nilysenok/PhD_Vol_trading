"""Sequential attempts with binding of every trading module across roles."""
import csv
from contextlib import contextmanager
import json
import os
import re
import subprocess
import sys
from .access import (require,clock_for,sha,FOLDER,completed,LOG,TEMP,signatures,
                     CALENDAR,DEVELOPMENT,append,active,obtain)
from .rebalance_views import rows,sheet


from .notice_gate import sources as old


def sources(n):
    from .access import SRC
    require(sha(SRC/'INDEX_NOTICE.md')=='31a7dc923be4ebf48c525ad5003b09dbccc27768b8614fb904bffdfb95d9eb74')
    return sorted(set(old(n))|{'../../science/sources/INDEX_NOTICE.md'})


@contextmanager
def attempt(n,role,name,run=None):
    require(__debug__ and role in ('screen','run','audit') and (role=='audit')==(run is not None))
    require(re.fullmatch('[a-z]+%d[a-z0-9]+'%n,name) is not None)
    require(n==433)
    clock,pins=clock_for(n)
    require(list(pins)==['index'])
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
        require(src['code']==signatures(files))
        if origin=='run':
            require(src['prior']['screen']==prior['screen'])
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
        yield dest,views,{k:TEMP/r['id'] for k,r in prior.items()}
        active(LOG,record,hashes)
        append(LOG,name,'COMPLETE',output={f.name:sha(f) for f in sorted(dest.iterdir())})
    except BaseException as e:
        append(LOG,name,'ERROR',error=repr(e)[:300])
        raise
