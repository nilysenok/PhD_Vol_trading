"""Count only dates with two or more distinct executed REF purchases."""
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import pandas as pd
from revision_market_verify import STATE,publication,read


CONTRACT = '83946ad58fcf0c3ca14996345776ee2d34c06a3831210a40a88067f576df8a93'
COMPARE = 'a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219'
PAPERS = frozenset('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split())
STAMP = re.compile(r'[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}')


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def summarize(group):
    keys = sorted([day,t] for day,papers in group.items() if len(papers)>=2 for t in papers)
    dates = len({d for d,_ in keys})
    tickers = len({t for _,t in keys})
    return dict(keys=keys,dates=dates,tickers=tickers,possible=dates>=20 and tickers>=5)


def process(frame):
    require(list(frame)==['i','t','entry'] and frame.i.dtype.kind in 'iu','projection')
    require(not frame.isna().any().any(),'missing value')
    require(len(PAPERS)==17 and dict(frame.i.value_counts())=={0:973,1:844},'books')
    events = []
    previous = None
    for i,t,entry in frame.itertuples(index=False,name=None):
        require(t in PAPERS and isinstance(entry,str) and STAMP.fullmatch(entry),'identity')
        dt = datetime.fromisoformat(entry)
        require('2015-01-01'<=entry[:10]<='2021-12-30' and '18:20:00'<=entry[11:]<'19:00:00','clock')
        current = i,t,entry
        require(previous is None or previous<current,'order')
        require(previous is None or previous[:2]!=(i,t) or previous[2][:10]!=entry[:10],'duplicate ticker-day')
        previous = current
        events.append((i,t,entry[:10],dt.year))
    groups = {f'{s}/{p}':defaultdict(set) for s in ('S5','S6') for p in ('R1','R2')}
    for i,t,day,y in events:
        groups[f'S{5+i}/R{1 if y<=2018 else 2}'][day].add(t)
    return {name:summarize(group) for name,group in groups.items()}


def load(inputs):
    evidence = json.loads(read(STATE/'revision_market_compare_01.json',COMPARE))
    inputs['compare'] = COMPARE
    require(evidence['stage']=='A' and evidence['status']=='PASS','A')
    source = STATE/'revision_market_author_01'
    meta,manifest,journal = publication(source,'A','author')
    inputs.update(manifest=manifest,journal=journal)
    require(manifest==evidence['author_sha256'] and journal==evidence['journals'][0],'binding')
    expected = meta['sha256']['T.parquet']
    require(isinstance(expected,str) and re.fullmatch('[a-f0-9]{64}',expected),'table SHA')
    raw = read(source/'T.parquet',expected)
    inputs['T'] = expected
    return pd.read_parquet(io.BytesIO(raw),columns=['i','t','entry'],filters=[('i','in',[0,1])])


def sync(f,b):
    require(f.write(b)==len(b),'write')
    f.flush()
    os.fsync(f.fileno())


def main():
    directory = STATE/'revision_support_author_01'
    require(STATE.resolve()==STATE,'output directory')
    directory.mkdir(exist_ok=False)
    with (directory/'journal.jsonl').open('xb') as f:
        inputs = {}
        def log(status,**fields):
            entry = dict(utc=datetime.now(timezone.utc).isoformat(),status=status,inputs=inputs,
                         card=CONTRACT,**fields)
            sync(f,(json.dumps(entry,sort_keys=True)+'\n').encode())
        log('START')
        try:
            inputs.update(code=sha(read(Path(__file__).resolve())),
                          verifier=sha(read(STATE.parent/'krugi/revision_market_verify.py')))
            read(STATE.parent/'kartochki/REVISION_PORTFOLIO_SUPPORT.md',CONTRACT)
            table = load(inputs)
            payload = json.dumps(process(table),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            with (directory/'result.json').open('xb') as out:
                sync(out,payload)
            log('SUCCESS',sha256=sha(payload))
        except BaseException as e:
            log('INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',reason=type(e).__name__)
            raise


if __name__=='__main__':
    main()
