"""Signed in-sample quantities for 346 only. All other clocks remain inaccessible."""
from contextlib import contextmanager, ExitStack
from pathlib import Path
from unittest.mock import patch
import json
import sys
import stage330 as core
from stage330 import a,flow3,flow7,screen7,old,forbidden
from flow7 import HERE,s,digest
import liquid
from panel70 import DEST
import amount346
import stage345

LIQUID='20d159cb003be9423744b6a26dbc64583a52367cd73de57efee187eb8629fdfd'
PANEL='0b889a78f6706899b4d57c5485f3390445d8133e83034b7d6c74fbbd30bb48c9'
INPUT='2e1d1607b6246969f2dac333eaac32a6837b0c9da854a187b16cdf1ae702e5ad'


def pins(stamps):
    assert Path(liquid.__file__).resolve()==HERE.parent/'liquid.py'
    assert liquid.gated.series is s.series and liquid.DEST==DEST
    assert stamps['../liquid.py']==LIQUID and stamps['../INPUT70.json']==INPUT
    assert json.loads((HERE.parent/'INPUT70.json').read_text())['local']['h1']==PANEL
    assert 'SCREEN346.md' in stamps and 'views346_01.json' in stamps
    return stamps


def freeze(n):
    assert n==346 and a.count(n)==1336
    stamps=flow7.freeze(n)
    return pins(core.retry327.pin(n,old.retry324.pin(n,stamps)))


def inode(path):
    item=path.stat()
    return item.st_dev,item.st_ino


class Local(a.Permit):
    def use(self,operation):
        assert a.CURRENT is self and self.started is False and not liquid.manifest
        assert (self.n,self.attempt)==(346,'01')
        self.started=True
        try:
            self.gate({})
            assert self.entry['external']['family']=='internal'
            pins(self.entry['files'])
            self.bound=inode(self.folder/'journal.jsonl')
            self.ready=False
            rank=old.driver7.s3rating.rank
            def prepare(n,f,g):
                assert n==self.n
                self.load(f,g)
                return rank(n,f,g)
            with patch.object(old.driver7.s3rating,'rank',prepare):
                result=operation(forbidden)
                assert self.ready and self.volume is None
                return result
        finally:
            self.started=False
            self.bound=None
            self.volume=None
            liquid.manifest.clear()

    def load(self,f,g):
        assert a.CURRENT is self and self.started is True and not self.ready
        assert (self.n,self.attempt)==(346,'01') and self.folder==s.ROOT/'346'/'01'
        path=self.folder/'journal.jsonl'
        assert inode(path)==self.bound
        records=list(map(json.loads,path.read_text().splitlines()))
        assert [x['event'] for x in records]==['START','PANEL']
        assert records[0]==self.entry and records[1]['last']=='2021-12-30'
        assert self.entry['external']==a.manifest(346,'01') and not liquid.manifest
        assert self.entry['number']==346 and self.entry['attempt']=='01'
        for name,value in pins(self.entry['files']).items():
            assert digest(HERE/name)==value
        grid=dict(g)
        try:
            liquid.manifest.update(started=True,first=self.entry,binding=(346,'01',self.bound))
            assert digest(DEST/'h1.parquet')==PANEL
            liquid.prepare(f,grid)
            assert digest(DEST/'h1.parquet')==PANEL and inode(path)==self.bound
            assert list(map(json.loads,path.read_text().splitlines()))==records
            self.stats={k:liquid.manifest[k] for k in ('valid','bars')}
            self.volume=(grid['v'].reshape(-1,9,17),grid['raw'].reshape(-1,9,17))
            self.ready=True
        finally:
            liquid.manifest.clear()


def before(n,folder,view,dates,d,base):
    guard=a.CURRENT
    assert type(guard) is Local and guard.started is True and guard.ready is True
    assert guard.n==n==346 and guard.folder==folder and view is forbidden
    assert dates[-1]==a.clock.LAST and guard.volume is not None
    features,coverage=amount346.measure(d,base,*guard.volume,liquid.o.T)
    guard.volume=None
    coverage.update(guard.stats)
    return dict(features=features,evidence=dict(family='internal',coverage=coverage))


def verify(first,data,folder,table):
    values=data['evidence']['coverage']
    assert min(values['valid'].values())>=.99 and values['scale']
    assert sum(values['ok'])>=.9*sum(values['rights'])>0
    assert sum(values['ok'])==values['eligible']
    return core.verify(first,data,folder,table).replace('Внутренние признаки.',
        'Часовые количества. Порядок бумаг INPUT70, только завершённые сессии.')


@contextmanager
def context():
    with core.context(),ExitStack() as stack:
        for obj,key,operation in ((a,'method',stage345.method),(flow3,'freeze',freeze),(a,'Permit',Local),
                  (screen7,'before',before),(core.review7,'verify',verify)):
            stack.enter_context(patch.object(obj,key,operation))
        yield


def main():
    job=sys.argv.pop(1)
    n,attempt=int(sys.argv[1]),sys.argv[2]
    assert __debug__ and (n,attempt)==(346,'01')
    with context():
        if job=='admit':
            with a.record(n,attempt).open('x') as out:
                print(json.dumps(a.method(n,attempt),indent=2),file=out)
        elif job=='freeze':
            print(len(freeze(n)))
        elif job=='flow':
            s.main(n,attempt,old.driver7.setup)
        else:
            assert job=='audit'
            import audit7
            assess=audit7.assess
            def wrapped(*args):
                states,files=assess(*args)
                key=f'VERIFY{n}.md'
                files[key]=files[key].replace('python3 -B audit7.py ','python3 -B stage346.py audit ')
                return states,files
            with patch.object(audit7,'assess',wrapped):
                audit7.main(n,attempt)


if __name__=='__main__':
    main()
