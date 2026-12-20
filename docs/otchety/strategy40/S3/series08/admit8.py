"""Precommitted count, including both stopped 07 prefixes. No loading from spec()."""
from hashlib import sha256
from pathlib import Path
import json
import sys
HERE=Path(__file__).resolve().parent
SOURCE=HERE.parents[1]/'science/sources'
sys.path.insert(0,str(SOURCE))
import research_clock as clock
import conditional as cond
PINS={
'research_clock':'f2e07a759370055a6ea57c9a8c6ccec6f50060d5f82939bca6e1af39d707350d',
'conditional':'0d751590643d1b97f22770bf02316d86bf82769aa96d9ed454add54badc88700',
'stable_observed':'c1f6942d38d45acaa68800c1ad642f0d38cb3bc0ce89d60e8fe60c066478af07',
'observed':'6016743ca7bfbe21991d4160e1b95f526a8a4ca2210abe4ed341bf82d87faf14',
'reliable_observed':'6af96f453e6429c1036709cfe13a7d691dbea6ee5f0b7789855caefe623939e0',
'influence':'de990df103ca91730b2a90ef37e9ff30a3ca56fe2d80ff3beffa9cb8cb08b24f',
'support_rank':'73f263aef64de74aa29f88aade636e8e4b95e5e891f21bc1ba8c9fce9dcc1024'}
SEVEN=HERE.parent/'series07'


def old_count():
    last=json.loads((SEVEN/'log349.jsonl').read_text().splitlines()[0])['files']
    files={p.name:p for p in SEVEN.glob('views*.json')}
    assert len(files)==42 and set(files)=={key for key in last if key.startswith('views')}
    reserve=0
    for name,p in files.items():
        raw=p.read_bytes()
        assert sha256(raw).hexdigest()==last[name]
        reserve+=len(json.loads(raw)['previews'])
    assert reserve==1417
    return reserve


def family(n):
    assert 350<=n<=355
    return 'ruonia'


def method(n,attempt):
    assert len(attempt)==2 and attempt.isdigit() and int(attempt)>0
    source=family(n)
    for name,pin in PINS.items():
        path=SOURCE/(name+'.py')
        assert sha256(path.read_bytes()).hexdigest()==pin
        if name in sys.modules:
            assert path==Path(sys.modules[name].__file__).resolve()
    views=[k+'_'+v for k in 'ABC' for v in ('close','next','entry','exit','both',
           'main_double_fee','both_double_fee')]+list('DEFGIJ')
    if n in (350,353):
        for period in ('normal','late'):
            views.extend(period+'_'+v for v in ['X','RAW','RES','Q','QRES','RES/X','RAW/X',
                         'RES/RAW','Q/X','QRES/Q','QRES/X'])
    assert len(views)==len(set(views))
    return dict(number=n,attempt=attempt,family=source,role='S3_development',clock=PINS['research_clock'],
          modules=PINS,spec=clock.spec(source),previews=views,ordinary=list('ABC'),
          parent='07/349',method='O12_5d',feature='rate' if n<353 else 'volume',primary='RES/X')


def record(n,attempt):
    return HERE/f'views{n}_{attempt}.json'


def manifest(n,attempt):
    declared=json.loads(record(n,attempt).read_text())
    assert declared==method(n,attempt)
    return declared


def count(n):
    reserve=old_count()
    for i in range(350,n+1):
        files=sorted(HERE.glob(f'views{i}_??.json'))
        assert files and all(path==record(i,f'{j:02}') for j,path in enumerate(files,1))
        for path in files:
            reserve+=len(manifest(i,path.stem[-2:])['previews'])
    return reserve


CURRENT=None


class Permit:
    def __init__(self,n,attempt,folder,entry):
        self.n,self.attempt,self.folder,self.entry=n,attempt,folder,entry
        self.started=False

    def gate(self,spec):
        from flow8 import s,digest
        assert CURRENT is self and self.started is True and self.folder==s.ROOT/str(self.n)/self.attempt
        reg=manifest(self.n,self.attempt)
        assert spec==reg['spec'] and self.entry['external']==reg
        assert self.entry['number']==self.n and self.entry['attempt']==self.attempt
        assert self.entry['event']=='START' and not (self.folder/'result.json').exists()
        entries=list(map(json.loads,(self.folder/'journal.jsonl').read_text().splitlines()))
        assert entries==[self.entry]
        for name,value in self.entry['files'].items():
            assert digest(HERE/name)==value
        assert record(self.n,self.attempt).name in self.entry['files']
        for name,pin in PINS.items():
            assert self.entry['files']['../../science/sources/'+name+'.py']==pin
        return True

    def use(self,operation):
        assert CURRENT is self and self.started is False
        self.started=True
        try:
            self.gate(self.entry['external']['spec'])
            raw=clock.load(family(self.n),self.gate)
            def view(*a,**kw):
                assert CURRENT is self and self.started is True
                return raw(*a,**kw)
            return operation(view)
        finally:
            self.started=False


if __name__=='__main__':
    n,attempt=int(sys.argv[1]),sys.argv[2]
    with record(n,attempt).open('x') as out:
        print(json.dumps(method(n,attempt),indent=2),file=out)
    print(count(n))
