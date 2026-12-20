"""Curve family. Sign code and declared input identities without calling load."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
import json
import os
import subprocess
import sys
import flow8
from flow8 import HERE,admit8 as a,digest
import curve_available as clock
import scipy

CODE='201c215e1d6a51763bf185bde47172a3b676b1cc01d359ec91b782249e9a8586'
OLD=a.method
ROLES=('normal','late','strict','strict_late','clean','clean_late')
KEYS=('X','RAW','RES','Q','QRES','RES/X','RAW/X','RES/RAW','Q/X','QRES/Q','QRES/X')


def spec():
    assert Path(clock.__file__)==a.SOURCE/'curve_available.py' and digest(Path(clock.__file__))==CODE
    pins=clock.spec()
    assert pins['curve_available.py']==CODE and scipy.__version__=='1.13.1'
    for k,v in pins.items():
        if k.endswith('.py'):
            assert digest(a.SOURCE/k)==v and Path(sys.modules[k[:-3]].__file__)==a.SOURCE/k
    return pins


def method(n,attempt):
    if n<356:
        return OLD(n,attempt)
    assert 356<=n<=361 and len(attempt)==2 and attempt.isdigit() and int(attempt)>0
    for name,pin in a.PINS.items():
        path=a.SOURCE/(name+'.py')
        assert digest(path)==pin
        if name in sys.modules:
            assert path==Path(sys.modules[name].__file__).resolve()
    views=[k+'_'+v for k in 'ABC' for v in ('close','next','entry','exit','both',
           'main_double_fee','both_double_fee')]+list('DEFGIJ')
    if n in (356,359):
        views.extend(label+'_'+item for label in ROLES for item in KEYS)
    assert len(set(views))==len(views)==(93 if n in (356,359) else 27)
    return dict(number=n,attempt=attempt,family='curve',role='S3_development',clock=CODE,
          modules=a.PINS,spec=spec(),previews=views,ordinary=list('ABC'),
          parent='07/349',method='O12_5d',feature='slope' if n<359 else 'bow',primary='RES/X')


class Active(a.Permit):
    def gate(self,pins):
        assert self.entry['external']['family']=='curve'
        for k,v in pins.items():
            if k.endswith('.py'):
                assert self.entry['files']['../../science/sources/'+k]==v
        return super().gate(pins)

    def use(self,operation):
        assert a.CURRENT is self and self.started is False
        self.started=True
        try:
            self.gate(spec())
            raw=clock.load(self.gate)
            def view(*args,**kw):
                assert a.CURRENT is self and self.started is True
                return raw(*args,**kw)
            return operation(view)
        finally:
            self.started=False


def freeze(n):
    assert 356<=n<=361
    files=flow8.freeze(n)
    extra={a.SOURCE/k:v for k,v in spec().items() if k.endswith('.py')}
    for args in (['ls-files','--error-unmatch','--'],['diff','--exit-code','HEAD','--']):
        subprocess.run(['git',*args,*map(str,extra)],cwd=HERE,check=True,stdout=subprocess.DEVNULL)
    for path,pin in extra.items():
        assert digest(path)==pin
        files[os.path.relpath(path,HERE)]=pin
    return files


@contextmanager
def context():
    with patch.object(a,'method',method),patch.object(a,'Permit',Active):
        yield


if __name__=='__main__':
    with context():
        n,attempt=int(sys.argv[1]),sys.argv[2]
        with a.record(n,attempt).open('x') as out:
            print(json.dumps(method(n,attempt),indent=2),file=out)
        print(a.count(n))
