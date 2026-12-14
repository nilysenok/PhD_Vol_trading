"""Independent D-215 check. Only earlier executed keys and daily net."""
from collections import Counter, defaultdict, deque
from datetime import date
from fractions import Fraction
from hashlib import sha256
import io
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sys

import pandas as pd
from revision_market_verify import STATE, publication, read, __file__ as VERIFIER

CARD = 'c4a31de7ca43aa08c527eb77baa443b49cb9e609bbf6c63d8b04460cf4c1a2d9'
PAIR = 'a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219'
SUPPORT = '0888060e958492642707110f1249140a85ff855396a45e7e918733cec7b89c42'
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
PARTS = ('S5/R1','S5/R2','S6/R1','S6/R2')
CONTROLS = ('REVERSE','NEUTRAL','DEPTH')
OUTPUT = 'revision_inversion_check_01'


def need(condition,reason):
    if not condition:
        raise ValueError(reason)


def unique(items):
    need(len(dict(items))==len(items),'duplicate field')
    return dict(items)


def decode(raw):
    return json.loads(raw,object_pairs_hook=unique)


def segment(i,d):
    return PARTS[2*i+int(d>='2019-01-01')]


def validate_date(d):
    need(type(d) is str and '2015-01-01'<=d<='2021-12-30' and date.fromisoformat(d).isoformat()==d,'date')


def support(obj):
    need(type(obj) is dict and set(obj)==set(PARTS),'parts')
    selected = defaultdict(set)
    for group,record in obj.items():
        i = int(group.startswith('S6'))
        need(type(record) is dict and set(record)=={'keys','dates','tickers','possible'},'record')
        keys = record['keys']
        need(type(keys) is list,'keys')
        prev = None
        dates,tickers = Counter(),set()
        for pair in keys:
            need(type(pair) is list and len(pair)==2,'pair')
            d,t = pair
            validate_date(d)
            need(t in NAMES and segment(i,d)==group,'membership')
            need(prev is None or prev<pair,'key order')
            prev = pair
            dates[d] += 1
            tickers.add(t)
            selected[i,d].add(t)
        need(all(n>=2 for n in dates.values()),'single')
        for k,n in [('dates',len(dates)),('tickers',len(tickers))]:
            need(type(record[k]) is int and record[k]==n,'counts')
        need(record['possible'] is (len(dates)>=20 and len(tickers)>=5),'threshold')
    return selected


def ticks(v):
    need(type(v) is float and math.isfinite(v),'binary64')
    return round(Fraction.from_float(v)*10**12)


def projection(frame,selected):
    need(list(frame)==['i','t','d','net'] and frame.net.dtype=='float64','projection')
    need(len(frame)==1765*17*2,'size')
    history = defaultdict(dict)
    prev = None
    for i,t,d,v in frame.itertuples(index=False,name=None):
        need(isinstance(i,Integral) and not isinstance(i,bool) and i in (0,1) and t in NAMES,'identity')
        validate_date(d)
        key = (i,t,d)
        need(prev is None or prev<key,'D order')
        prev = key
        history[i,d][t] = ticks(v)
    calendar = sorted({d for _,d in history})
    need(len(calendar)==1765 and len(history)==3530 and
         all(len(day)==17 for day in history.values()),'common grid')
    need(selected.keys()<=history.keys(),'support subset')
    return calendar,history


def snapshot(debts):
    breadth = Counter(d for queue in debts.values() for d,_ in queue)
    return {t:(sum(v for _,v in queue),sum(v*(breadth[d]-1) for d,v in queue))
            for t,queue in debts.items()}


def settle(queue,d,v):
    if v<0:
        queue.append((d,-v))
    while v>0 and queue:
        when,amount = queue.popleft()
        v -= amount
        if v<0:
            queue.appendleft((when,-v))


def classify(d,available,before):
    ratio = {t:Fraction(h,16*depth) if depth else Fraction(0)
             for t,(depth,h) in before.items()}
    avg = sum(ratio.values())/17
    key = {t:(sha256(f'{d}|{t}'.encode()).hexdigest(),t) for t in available}
    low = sorted(t for t in available if ratio[t]<=avg)
    high = sorted(available.difference(low))
    for x in low:
        for y in high:
            triple = [d,x,y]
            yield 'REVERSE',triple
            if key[y]<key[x]:
                yield 'NEUTRAL',triple
            if (before[y][0],key[y])<(before[x][0],key[x]):
                yield 'DEPTH',triple


def summarize(pairs):
    need(pairs==sorted(pairs) and len({tuple(row) for row in pairs})==len(pairs),'pairs order')
    nd,nx,ny = [len({row[j] for row in pairs}) for j in range(3)]
    return dict(pairs=pairs,dates=nd,left=nx,right=ny,possible=nd>=20 and nx>=5 and ny>=5)


def scan(calendar,history,selected):
    trace = sha256()
    groups = {f'{p}/{c}':[] for p in PARTS for c in CONTROLS}
    for i in range(2):
        debts = {t:deque() for t in NAMES}
        for d in calendar:
            before = snapshot(debts)
            day = history[i,d]
            if (i,d) in selected:
                for control,triple in classify(d,selected[i,d],before):
                    groups[segment(i,d)+'/'+control].append(triple)
            for t in NAMES:
                depth,h = before[t]
                trace.update(f'{i}|{d}|{t}|{day[t]}|{depth}|{h}\n'.encode())
                settle(debts[t],d,day[t])
    return dict(trace=trace.hexdigest(),groups={k:summarize(v) for k,v in groups.items()})


def load(hashes):
    read(STATE.parent/'kartochki'/'REVISION_INVERSION.md',CARD)
    prev = STATE/'revision_support_check_01'
    journal = [decode(line) for line in read(prev/'journal.jsonl',SUPPORT).splitlines()]
    need([row['status'] for row in journal]==['START','SUCCESS'] and
         journal[0]['role']=='independent','D214 journal')
    h = journal[1]['sha256']
    need(type(h) is str and len(h)==64,'result SHA')
    hashes['support_result'] = h
    selected = support(decode(read(prev/'result.json',h)))
    pair = decode(read(STATE/'revision_market_compare_01.json',PAIR))
    need(pair['stage']=='A' and pair['status']=='PASS','comparison')
    base = STATE/'revision_market_check_02'
    manifest,m,j = publication(base,'A','independent')
    hashes.update(manifest=m,journal=j)
    need(m==pair['check_sha256'] and len(pair['journals'])==2 and j==pair['journals'][1],'A binding')
    prior = journal[1]['inputs']
    need(prior['comparison']==PAIR and prior['manifest']==m and prior['journal']==j,'D214 binding')
    digest = manifest['sha256']['D.parquet']
    need(type(digest) is str and len(digest)==64,'D SHA')
    hashes['D.parquet'] = digest
    raw = read(base/'D.parquet',digest)
    frame = pd.read_parquet(io.BytesIO(raw),columns=['i','t','d','net'],filters=[('i','in',[0,1])])
    calendar,history = projection(frame,selected)
    return calendar,history,selected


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
            need(log.write(raw)==len(raw),'journal')
            os.fsync(log.fileno())

        hashes = dict(contract=CARD,comparison=PAIR,support_journal=SUPPORT)
        record('START',role='independent',inputs=hashes)
        try:
            sync_directory(STATE)
            sync_directory(target)
            hashes['code'] = sha256(read(Path(__file__).resolve())).hexdigest()
            hashes['verify'] = sha256(read(Path(VERIFIER).resolve())).hexdigest()
            data = encode(scan(*load(hashes)))
            with (target/'result.json').open('xb') as f:
                need(f.write(data)==len(data),'result')
                f.flush()
                os.fsync(f.fileno())
            sync_directory(target)
            digest = sha256(data).hexdigest()
            read(target/'result.json',digest)
        except BaseException as exc:
            status = 'ERROR' if isinstance(exc,Exception) else 'INTERRUPTED'
            record(status,inputs=hashes,error=type(exc).__name__)
            raise
        record('SUCCESS',inputs=hashes,sha256=digest)


if __name__=='__main__':
    need(len(sys.argv)==1,'no arguments')
    run()
