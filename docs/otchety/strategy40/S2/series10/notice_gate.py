"""Sequential attempts with binding of every trading module across roles."""
import csv
from contextlib import contextmanager
import json
import os
import re
import subprocess
import sys
from .access import (require,clock_for,sources as base_sources,sha,FOLDER,completed,LOG,TEMP,signatures,
                     CALENDAR,DEVELOPMENT,append,active,obtain)
from .notice_views import rows,sheet


PINS={'stable_observed.py':'c1f6942d38d45acaa68800c1ad642f0d38cb3bc0ce89d60e8fe60c066478af07',
      'conditional.py':'0d751590643d1b97f22770bf02316d86bf82769aa96d9ed454add54badc88700',
      'observed.py':'6016743ca7bfbe21991d4160e1b95f526a8a4ca2210abe4ed341bf82d87faf14',
      'STABILITY.md':'769bd9d4fd6978bea134478176eabdb2f829ddff6b080bc16d2a90a7d796a8ae'}


def sources(n):
    from .retry_forecast import c,predict
    from . import access
    require(all(sha(access.SRC/k)==value for k,value in PINS.items()))
    for module in ('stable_observed.py','conditional.py','observed.py'):
        lib=sys.modules['science.sources.'+module[:-3]]
        require(access.Path(lib.__file__).resolve()==access.SRC/module)
    import scipy
    require(scipy.__version__=='1.13.1')
    require(sha(access.SRC/'SOLVER.md')=='860ac0821956d0f6731539fc74d0a771127a43dc3597072bfb50cd4b82b8371b')
    solver='reliable_observed.py'
    require(sha(access.SRC/solver)=='6af96f453e6429c1036709cfe13a7d691dbea6ee5f0b7789855caefe623939e0')
    require(access.Path(sys.modules['science.sources.reliable_observed'].__file__).resolve()==access.SRC/solver)
    extra={'METALS.md','../../science/sources/SOLVER.md','../../science/sources/'+solver}
    from science.sources import influence
    require(access.Path(influence.__file__).resolve()==access.SRC/'influence.py')
    for f,h in dict([
        ('INFLUENCE.md','29c9fda5b4e109f57171621612ac288d337fef6c1f81f7c30d88cc53d043e739'),
        ('influence.py','de990df103ca91730b2a90ef37e9ff30a3ca56fe2d80ff3beffa9cb8cb08b24f'),
        ('ANNOUNCEMENTS.md','8175a8b3bd9729e6ef0c9e18639eb1573785d0aa6ecb13fec314335f1092799d')
    ]).items():
        require(sha(access.SRC/f)==h)
        extra.add('../../science/sources/'+f)
    return sorted(set(base_sources(n))|extra|
                  {'../../science/sources/'+k for k in (*PINS,'METAL_CODES.md','OBSERVED.md')})


@contextmanager
def attempt(n,role,name,run=None):
    require(__debug__ and role in ('screen','run','audit') and (role=='audit')==(run is not None))
    require(re.fullmatch('[a-z]+%d[a-z0-9]+'%n,name) is not None)
    require(n==429)
    clock,pins=clock_for(n)
    require(list(pins)==['cbr'])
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
