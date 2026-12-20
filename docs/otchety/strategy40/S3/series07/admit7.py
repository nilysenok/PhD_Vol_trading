"""Only metadata before START. Every attempt has its own precommitted preview register."""
from hashlib import sha256
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parents[1]/'science/sources'
sys.path.insert(0,str(SOURCE))
import external_clock as clock
import conditional as cond
CLOCK = SOURCE/'external_clock.py'
PREDICT = SOURCE/'conditional.py'
PIN = '3ab2f7e6ac301d909494f0ec41ad780e89a18b2558d79fd4522c6944247ea148'
assert CLOCK==Path(clock.__file__).resolve() and PREDICT==Path(cond.__file__).resolve()


def family(n):
    assert 310<=n<=313
    return 'usd'


def method(n,attempt):
    source = family(n)
    assert sha256(CLOCK.read_bytes()).hexdigest()==PIN
    views = [k+'_'+v for k in 'ABC' for v in
             ('close','next','entry','exit','both','main_double_fee','both_double_fee')]
    views.extend(list('DEFGIJ'))
    if n==310:
        for period in ('normal','late'):
            views.extend(period+'_'+v for v in ['X','RAW','RES','Q','QRES','RES/X','RAW/X',
                         'RES/RAW','Q/X','QRES/Q','QRES/X'])
    assert len(views)==len(set(views))
    return dict(number=n,attempt=attempt,family=source,role='S3_development',clock=PIN,
                spec=clock.spec(source),previews=views,ordinary=list('ABC'))


def record(n,attempt):
    return HERE/f'views{n}_{attempt}.json'


def manifest(n,attempt):
    declared = json.loads(record(n,attempt).read_text())
    assert declared==method(n,attempt)
    return declared


def count(n):
    reserve = 0
    for i in range(310,n+1):
        files = sorted(HERE.glob(f'views{i}_??.json'))
        assert files
        for path in files:
            reserve += len(manifest(i,path.stem[-2:])['previews'])
    return reserve


CURRENT = None


class Permit:
    def __init__(self,n,attempt,folder,entry):
        self.n,self.attempt,self.folder,self.entry = n,attempt,folder,entry
        self.started = False

    def gate(self,spec):
        from flow7 import s,digest
        assert CURRENT is self and self.started is True and self.folder==s.ROOT/str(self.n)/self.attempt
        reg = manifest(self.n,self.attempt)
        assert spec==reg['spec'] and self.entry['external']==reg
        assert self.entry['number']==self.n and self.entry['attempt']==self.attempt
        assert self.entry['event']=='START' and not (self.folder/'result.json').exists()
        entries = list(map(json.loads,(self.folder/'journal.jsonl').read_text().splitlines()))
        assert entries==[self.entry]
        for name,value in self.entry['files'].items():
            assert digest(HERE/name)==value
        assert record(self.n,self.attempt).name in self.entry['files']
        return True

    def use(self,operation):
        assert CURRENT is self and self.started is False
        self.started = True
        try:
            self.gate(self.entry['external']['spec'])
            raw = clock.load(family(self.n),self.gate)
            def view(*a,**kw):
                assert CURRENT is self and self.started is True
                return raw(*a,**kw)
            return operation(view)
        finally:
            self.started = False


if __name__=='__main__':
    n,attempt = int(sys.argv[1]),sys.argv[2]
    with record(n,attempt).open('x') as out:
        print(json.dumps(method(n,attempt),indent=2),file=out)
