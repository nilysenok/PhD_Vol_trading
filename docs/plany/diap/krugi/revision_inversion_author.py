"""Necessary pairwise order differences only. No ranking or trading decisions."""
from collections import Counter, OrderedDict, defaultdict
from datetime import date, datetime, timezone
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import pandas as pd
from revision_market_verify import STATE,publication,read


CONTRACT = 'c4a31de7ca43aa08c527eb77baa443b49cb9e609bbf6c63d8b04460cf4c1a2d9'
COMPARE = 'a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219'
JOURNAL = 'b45d9cf475a6aa5b6e165cfefad7b4bf58477008f6308a2888fee9adbb1a3278'
PAPERS = tuple(sorted('AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()))
PARTS = {f'S{5+i}/R{p}' for i in [0,1] for p in [1,2]}
CONTROLS = ['REVERSE','NEUTRAL','DEPTH']


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(b):
    return hashlib.sha256(b).hexdigest()


def unique(pairs):
    d = dict(pairs)
    require(len(d)==len(pairs),'duplicate JSON key')
    return d


def valid(d):
    require(type(d) is str and '2015-01-01'<=d<='2021-12-30' and
            date.fromisoformat(d).isoformat()==d,'calendar')


def part(i,d):
    return f"S{5+i}/R{1 if d<'2019-01-01' else 2}"


def support(groups):
    require(type(groups) is dict and set(groups)==PARTS,'D214 keys')
    observed = [defaultdict(list),defaultdict(list)]
    for name,value in groups.items():
        i = int(name[1])-5
        require(set(value)=={'keys','dates','tickers','possible'},'D214 fields')
        keys = value['keys']
        require(type(keys) is list and keys==sorted(keys),'D214 order')
        dates,tickers = Counter(),set()
        for pair in keys:
            require(type(pair) is list and len(pair)==2,'D214 pair')
            d,t = pair
            valid(d)
            require(name==part(i,d) and t in PAPERS and t not in observed[i][d],'D214 membership')
            observed[i][d].append(t)
            dates[d] += 1
            tickers.add(t)
        require(all(v>=2 for v in dates.values()),'D214 single')
        for field,n in (('dates',len(dates)),('tickers',len(tickers))):
            require(type(value[field]) is int and value[field]==n,'D214 count')
        require(value['possible'] is (len(dates)>=20 and len(tickers)>=5),'D214 possible')
    return observed


def ticks(x):
    require(math.isfinite(x),'net')
    return round(Fraction.from_float(float(x))*10**12)


def grid(frame,observed):
    require(list(frame)==['i','t','d','net'] and frame.i.dtype.kind in 'iu' and
            frame.net.dtype.kind=='f' and frame.net.dtype.itemsize==8,'schema')
    require(not frame.isna().any().any(),'NA')
    calendar = None
    periods = [defaultdict(dict),defaultdict(dict)]
    last = None
    for i,t,d,x in frame.itertuples(index=False,name=None):
        require(i in (0,1) and t in PAPERS,'book or paper')
        valid(d)
        key = i,t,d
        require(last is None or last<key,'grid order/duplicate')
        last = key
        periods[i][d][t] = ticks(x)
    for i,series in enumerate(periods):
        if calendar is None:
            calendar = sorted(series)
        require(len(calendar)==1765 and sorted(series)==calendar and observed[i].keys()<=series.keys(),'coverage')
        require(all(tuple(papers)==PAPERS for papers in series.values()),'incomplete grid')
    return periods


def settle(ledger,d,change):
    if change<0:
        ledger[d] = -change
    while change>0 and ledger:
        first = next(iter(ledger))
        used = min(ledger[first],change)
        change -= used
        ledger[first] -= used
        if not ledger[first]:
            del ledger[first]


def snapshot(ledger):
    counts = Counter(d for account in ledger.values() for d in account)
    return {t:(sum(account.values()),sum(v*(counts[d]-1) for d,v in account.items()))
            for t,account in ledger.items()}


def inversions(d,state,papers):
    scores = {t:Fraction(h,16*v) if v else Fraction(0) for t,(v,h) in state.items()}
    total = sum(scores.values())
    tags = {t:(sha((d+'|'+t).encode()),t) for t in papers}
    for x in papers:
        for y in papers:
            if 17*scores[x]<=total<17*scores[y]:
                yield 'REVERSE',[d,x,y]
                if tags[y]<tags[x]:
                    yield 'NEUTRAL',[d,x,y]
                if (state[y][0],tags[y])<(state[x][0],tags[x]):
                    yield 'DEPTH',[d,x,y]


def summary(pairs):
    require(len(pairs)==len(set(map(tuple,pairs))),'duplicate inversion')
    n,a,b = [len({pair[k] for pair in pairs}) for k in range(3)]
    return dict(pairs=sorted(pairs),dates=n,left=a,right=b,possible=n>=20 and a>=5 and b>=5)


def process(frame,groups):
    observed = support(groups)
    periods = grid(frame,observed)
    trace = hashlib.sha256()
    output = {key+'/'+c:[] for key in PARTS for c in CONTROLS}
    for i,series in enumerate(periods):
        ledger = {t:OrderedDict() for t in PAPERS}
        for d in sorted(series):
            amounts = series[d]
            state = snapshot(ledger)
            for t in PAPERS:
                debt,weight = state[t]
                trace.update(f'{i}|{d}|{t}|{amounts[t]}|{debt}|{weight}\n'.encode())
            if d in observed[i]:
                for control,pair in inversions(d,state,observed[i][d]):
                    output[part(i,d)+'/'+control].append(pair)
            for t in PAPERS:
                settle(ledger[t],d,amounts[t])
    return dict(trace=trace.hexdigest(),groups={k:summary(v) for k,v in output.items()})


def prior(inputs):
    path = STATE/'revision_support_author_01'
    rows = read(path/'journal.jsonl',JOURNAL).splitlines()
    inputs['support_journal'] = JOURNAL
    log = [json.loads(row,object_pairs_hook=unique) for row in rows]
    require([x['status'] for x in log]==['START','SUCCESS'],'support journal')
    digest = log[-1]['sha256']
    require(re.fullmatch('[a-f0-9]{64}',digest),'support hash')
    payload = read(path/'result.json',digest)
    inputs['support_result'] = digest
    return json.loads(payload,object_pairs_hook=unique)



def load(inputs):
    evidence = json.loads(read(STATE/'revision_market_compare_01.json',COMPARE))
    inputs['compare'] = COMPARE
    require(evidence['stage']=='A' and evidence['status']=='PASS','A')
    source = STATE/'revision_market_author_01'
    meta,manifest,journal = publication(source,'A','author')
    inputs.update(manifest=manifest,journal=journal)
    require(manifest==evidence['author_sha256'] and journal==evidence['journals'][0],'binding')
    expected = meta['sha256']['D.parquet']
    require(isinstance(expected,str) and re.fullmatch('[a-f0-9]{64}',expected),'table SHA')
    raw = read(source/'D.parquet',expected)
    inputs['D'] = expected
    return pd.read_parquet(io.BytesIO(raw),columns=['i','t','d','net'],filters=[('i','in',[0,1])])


def sync(f,b):
    require(f.write(b)==len(b),'write')
    f.flush()
    os.fsync(f.fileno())


def main():
    directory = STATE/'revision_inversion_author_01'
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
            read(STATE.parent/'kartochki/REVISION_INVERSION.md',CONTRACT)
            candidates = prior(inputs)
            table = load(inputs)
            payload = json.dumps(process(table,candidates),sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            with (directory/'result.json').open('xb') as out:
                sync(out,payload)
            log('SUCCESS',sha256=sha(payload))
        except BaseException as e:
            log('INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR',reason=type(e).__name__)
            raise


if __name__=='__main__':
    main()
