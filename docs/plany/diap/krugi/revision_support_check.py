"""Independent D-214 necessary support check on two immutable REF projections."""
from datetime import datetime
import hashlib
import io
import json
from numbers import Integral
import os
from pathlib import Path
import re
import sys

import pandas as pd
from revision_market_verify import STATE, publication, read, __file__ as VERIFIER

CARD = '83946ad58fcf0c3ca14996345776ee2d34c06a3831210a40a88067f576df8a93'
PAIR = 'a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219'
ALLOWED = frozenset('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
OUTPUT = 'revision_support_check_01'
PROJECTION = ['i','t','entry']


def require(ok,field):
    if not ok:
        raise ValueError(field)


def bound(rows):
    require(list(rows)==PROJECTION and len(ALLOWED)==17,'schema')
    days = [{},{}]
    counts = [0,0]
    prev = None
    for i,t,stamp in rows.itertuples(index=False,name=None):
        require(isinstance(i,Integral) and not isinstance(i,bool) and i in (0,1),'index')
        require(isinstance(t,str) and t in ALLOWED,'ticker')
        require(isinstance(stamp,str) and re.fullmatch(
            r'[0-9]{4}-[0-9]{2}-[0-9]{2}T18:[2-5][0-9]:[0-5][0-9]',stamp),'MSK format')
        date = datetime.fromisoformat(stamp).date().isoformat()
        require('2015-01-01'<=date<='2021-12-30','R')
        key = (i,t,stamp)
        require(prev is None or prev<=key,'order')
        prev = key
        entries = days[i].setdefault(date,set())
        require(t not in entries,'duplicate')
        entries.add(t)
        counts[i] += 1
    require(counts==[973,844],'REF counts')
    result = {}
    for family,calendar in zip(('S5','S6'),days):
        for part in ('R1','R2'):
            eligible = {d for d,s in calendar.items()
                        if len(s)>=2 and ('R1' if d<'2019-01-01' else 'R2')==part}
            keys = [[d,t] for d in sorted(eligible) for t in sorted(calendar[d])]
            nt = len({t for _,t in keys})
            result[family+'/'+part] = dict(keys=keys,dates=len(eligible),tickers=nt,
                                           possible=len(eligible)>=20 and nt>=5)
    return result


def load(hashes):
    read(STATE.parent/'kartochki'/'REVISION_PORTFOLIO_SUPPORT.md',CARD)
    pair = json.loads(read(STATE/'revision_market_compare_01.json',PAIR))
    require(pair['status']=='PASS' and pair['stage']=='A','A comparison')
    base = STATE/'revision_market_check_02'
    manifest,h,j = publication(base,'A','independent')
    hashes.update(manifest=h,journal=j)
    require(pair['check_sha256']==h and pair['journals']==[pair['journals'][0],j],'binding')
    digest = manifest['sha256']['T.parquet']
    require(isinstance(digest,str) and re.fullmatch('[a-f0-9]{64}',digest),'T hash')
    hashes['T.parquet'] = digest
    raw = read(base/'T.parquet',digest)
    return pd.read_parquet(io.BytesIO(raw),columns=['i','t','entry'],filters=[('i','in',[0,1])])


def encode(obj):
    return (json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False)+'\n').encode()


def sync_directory(path):
    fd = os.open(path,os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def run():
    target = STATE/OUTPUT
    target.mkdir()
    with (target/'journal.jsonl').open('xb',buffering=0) as log:
        def record(status,**detail):
            raw = encode(dict(status=status,**detail))
            require(log.write(raw)==len(raw),'journal')
            os.fsync(log.fileno())

        hashes = dict(contract=CARD,comparison=PAIR)
        record('START',role='independent',inputs=hashes)
        try:
            sync_directory(STATE)
            sync_directory(target)
            hashes['code'] = hashlib.sha256(read(Path(__file__).resolve())).hexdigest()
            hashes['verify'] = hashlib.sha256(read(Path(VERIFIER).resolve())).hexdigest()
            data = encode(bound(load(hashes)))
            with (target/'result.json').open('xb') as f:
                require(f.write(data)==len(data),'result')
                f.flush()
                os.fsync(f.fileno())
            sync_directory(target)
            digest = hashlib.sha256(data).hexdigest()
            read(target/'result.json',digest)
        except BaseException as exc:
            status = 'ERROR' if isinstance(exc,Exception) else 'INTERRUPTED'
            record(status,inputs=hashes,error=type(exc).__name__)
            raise
        record('SUCCESS',inputs=hashes,sha256=digest)


if __name__=='__main__':
    require(len(sys.argv)==1,'no arguments')
    run()
