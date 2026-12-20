"""Both generated C131 pairs; test saved-only attribution, accounting, damage and access."""
from pathlib import Path
import tempfile
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import runner
from runner import (HERE,TEMP,ROLES,KEYS,require,checked_bytes,parse_entry,sha,
                    directory_sync,journal,table,compare,publish,versions,claim,select)
from saved import artificial


def refused(check,label):
    try:
        check()
    except (ValueError,FileNotFoundError,FileExistsError):
        return
    raise AssertionError(label)


def stress(kind,emit):
    books = artificial(kind)
    report = compare(*books)
    require(report['V']['rows']==90 and report['P']['rows']==567 and report['J']['rows']==119
            and report['T']['rows']==(0 if kind=='cash' else 1547),'counts')
    old = list(map(parse_entry,checked_bytes(HERE.parent/f'preflight/check02-{kind}.jsonl').splitlines()))
    require(all(len(select(e['files']))==65 for e in old if e['event']=='PUBLISHED'),'plan inventory')
    sizes = {}
    with tempfile.TemporaryDirectory(dir=TEMP) as folder:
        root = Path(folder)
        recovered = []
        for role,book in zip(ROLES,books):
            sub = root/role
            sub.mkdir()
            pins = {k+'.parquet':v['sha'] for k,v in publish(sub,book).items()}
            recovered.append({k:table(sub,pins,k+'.parquet') for k in KEYS})
            refused(lambda:publish(sub,book),'overwrite')
            bad = dict(pins)
            bad['J.parquet'] = '0'*64
            refused(lambda:table(sub,bad,'J.parquet'),'digest')
            sizes[role] = sum(x.stat().st_size for x in sub.iterdir())
        require(report==compare(*recovered),'readback')
        denied = claim('author','a'*64)
        require(denied['calls']==0,'scope')
        prev = runner.COORD
        try:
            runner.COORD = root
            refused(lambda:runner.authorize('author'),'no approval')
            refused(lambda:runner.authorize('other'),'bad role')
        finally:
            runner.COORD = prev
        del recovered
    bad = books[1]['D']
    bad.loc[0,'net'] += 3.e-12
    refused(lambda:compare(*books),'amount change')
    books[1]['D'] = books[0]['D'].copy()
    books[1]['D'].loc[0,'t'] = 'BAD'
    refused(lambda:compare(*books),'key change')
    books[1]['D'] = books[0]['D'].copy()
    books[0]['D'].loc[0,'net'] = 1.e-16
    books[1]['D'].loc[0,'net'] = -1.e-16
    refused(lambda:compare(*books),'sign')
    emit('FIXTURE',kind=kind,report=report,bytes=sizes)


def tests(artifact):
    require(artifact.parent==HERE and artifact.name.startswith('synthetic') and artifact.suffix=='.jsonl',
            'output')
    with artifact.open('xb') as f:
        emit = journal(f)
        now = time.monotonic()
        frozen = versions()
        emit('START',code=frozen,scope='generated',calls=0)
        directory_sync(HERE)
        try:
            for kind in ('cash','positive'):
                stress(kind,emit)
            require(frozen==versions(),'drift')
            emit('PASS',elapsed=time.monotonic()-now,calls=0)
        except BaseException as e:
            emit('ERROR',reason=str(e),calls=0)
            raise


if __name__=='__main__':
    tests(HERE/sys.argv[1])
