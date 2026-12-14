"""D-216. Unattainable per-date future-information bounds, independent role."""
from collections import defaultdict
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
import io
import json
import math
from numbers import Integral
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import revision_market_check_reader as reader
from revision_market_verify import STATE, publication, read, __file__ as VERIFIER

CARD = '681fc6b1ab3f6f04d10655b4d31870458cbcb1c131a070f1a41cb643e467e974'
PAIR = 'a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219'
READER = '8d2b7e33e1bac9a0cf2771f762aace693935ebdd87603305f89c710b44ce1113'
OUTPUT = 'revision_hold_bound_check_01'
NAMES = 'AFLT ALRS HYDR IRAO LKOH LSRG MGNT MOEX MTLR MTSS NVTK OGKB PHOR RTKM SBER TATN VTBR'.split()
COLS = dict(D='i t d exp net'.split(),T='i t entry exit net'.split())
POS = 'ticker vremya open close position div'.split()
EPS = Fraction(2,10**12)
REFERENCE = ((56.259832958422166,-4.932511002586291),(55.887028891073584,-4.315125178115217))


def need(test,msg):
    if not test:
        raise ValueError(msg)


def close(x,y):
    need(math.isfinite(x) and math.isfinite(y) and abs(x-y)<=2e-12,'money')


def time_check(value,day=False):
    dt = datetime.fromisoformat(value)
    need((dt.date().isoformat() if day else dt.isoformat(timespec='seconds'))==value
         and dt.tzinfo is None and '2015-01-01'<=value[:10]<='2021-12-30','R timestamp')


def panels(daily,trades):
    days,orders = defaultdict(dict),defaultdict(list)
    totals = [0,0]
    for k,frame in [('D',daily),('T',trades)]:
        need(list(frame)==COLS[k] and frame.net.dtype=='float64','projection')
        prev = None
        for i,t,a,b,v in frame.itertuples(index=False,name=None):
            need(isinstance(i,Integral) and not isinstance(i,bool) and i in (0,1)
                 and t in NAMES and math.isfinite(v),'identity')
            key = (i,t,a)
            need(prev is None or prev<key,'panel order')
            prev = key
            if k=='D':
                time_check(a,True)
                need(isinstance(b,(float,int)) and not isinstance(b,bool) and 0<=b<=1,'exposure')
                days[i,t][a] = (b>0,v)
            else:
                time_check(a)
                time_check(b)
                need('18:20:00'<=a[11:]<'19:00:00' and a[:10]<b[:10],'campaign time')
                prior = orders[i,t]
                need(not prior or prior[-1][1][:10]<a[:10],'overlap')
                prior.append((a,b,v))
                totals[i] += 1
    need(totals==[973,844],'T counts')
    dates = list(days[0,NAMES[0]])
    need(len(dates)==1765 and len(days)==34 and all(list(row)==dates for row in days.values()),'calendar')
    return days,orders,dates


def raw_grid(frame,dates):
    need(list(frame)==POS and not frame.isna().any().any() and set(frame.ticker)==set(NAMES),'positions')
    need(frame.position.isin([0,1]).all(),'position')
    values = frame[['open','close','div']].to_numpy(dtype=float)
    need(np.isfinite(values).all() and (values[:,:2]>0).all(),'prices')
    ts = pd.to_datetime(frame.vremya,errors='raise')
    need(ts.dt.tz is None and ts.notna().all() and ts.min()>=pd.Timestamp('2014-01-01')
         and ts.max()<pd.Timestamp('2021-12-31') and (ts.dt.floor('s')==ts).all(),'timestamp')
    need((frame.loc[ts<pd.Timestamp('2015-01-01'),'position']==0).all(),'warmup')
    out = frame.assign(vremya=ts).sort_values(['ticker','vremya']).reset_index(drop=True)
    gap = out.groupby('ticker').vremya.diff().dropna()
    need((gap>=pd.Timedelta(minutes=10)).all(),'bar spacing')
    calendar = out.vremya.dt.normalize().unique()
    need(sorted(str(d)[:10] for d in calendar if str(d)[:10]>='2015-01-01')==dates,'raw calendar')
    return out


def reconstruct(bars):
    """Daily net witnesses and transitions. Only the two pre-u bars enter p."""
    terms = defaultdict(list)
    spans = []
    x = 0
    last_close = None
    opened = None
    for stamp,o,c,y,div in bars:
        d = stamp[:10]
        if x or y:
            g = math.log(o/last_close) if x else 0.
            dv = .87*div if x else 0.
            body = math.log(c/o) if y else 0.
            fee = .0005*abs(y-x)
            terms[d].extend((g,dv,body,-fee))
            if not x:
                opened = stamp
                initial = o
                p = -.0005 + body
                first = None
                alt = None
            elif not y:
                need(opened[:10]<d,'intraday exit')
                spans.append((opened,stamp,alt))
                opened = None
            elif d==opened[:10] and d>='2016-01-01' and opened[11:]=='18:20:00':
                if stamp[11:]=='18:30:00':
                    first = int(c>=initial)
                    p += (g+dv)
                    p += body
                elif first is not None and alt is None and '18:40:00'<=stamp[11:]<'19:00:00':
                    z = (p+(g+dv))-.0005
                    alt = (first,z)
        x,last_close = y,c
    need(x==0,'open campaign')
    return {d:math.fsum(v) for d,v in terms.items()},spans


def witness(daily,trades,bars,t,cells):
    observed,spans = reconstruct(bars)
    need(len(spans)==len(trades) and observed.keys()<=daily.keys(),'transitions')
    for d,(active,amount) in daily.items():
        need(active==(d in observed),'active date')
        if active:
            close(amount,observed[d])
        else:
            need(amount==0.,'inactive money')
    dates = list(daily)
    index = {d:j for j,d in enumerate(dates)}
    adjustable = {}
    for (a,b,alt),(entry,exit_,net) in zip(spans,trades):
        need((a,b)==(entry,exit_) and daily[b[:10]][0],'transition match')
        covered = dates[index[a[:10]]:index[b[:10]]+1]
        close(math.fsum(daily[d][1] for d in covered),net)
        if alt is not None:
            s,z = alt
            cells[2*(int(a[:4])-2016)+s].append((a[:10],t))
            for d in covered:
                adjustable[d] = Fraction.from_float(z) if d==a[:10] else Fraction(0)
    return adjustable


def partitions(cells):
    def enough(mask):
        dated = set()
        tickers = set()
        for bit,cell in enumerate(cells):
            if mask & (1<<bit):
                for d,t in cell:
                    dated.add(d)
                    tickers.add(t)
        return len(dated)>=20 and len(tickers)>=5
    return sum(enough(mask) and enough(63^mask) for mask in range(1,63,2))


def paper(daily,adjustable):
    n = 0
    wins = [0]*3
    draw = [Fraction(0)]*3
    trough = draw.copy()
    for j,(d,(active,v)) in enumerate(daily.items()):
        base = Fraction.from_float(v)
        change = d in adjustable
        upper = max(base,(base+adjustable[d])/2) if change else base
        values = (base,upper,upper+EPS if change else upper)
        if active:
            n += 1
            wins[0] += base>0
            wins[1] += upper>0
            wins[2] += upper>=-EPS if change else upper>0
        # Starting at the first closing mark, draw[j] = min(0, draw[j-1]+value[j]).
        if j:
            for k,amount in enumerate(values):
                draw[k] = min(Fraction(0),draw[k]+amount)
                trough[k] = min(trough[k],draw[k])
    need(n>0,'empty denominator')
    return [n,*wins,*trough]


def family(i,grid,days,orders):
    cells = [[] for _ in range(12)]
    papers = {}
    for t,piece in grid.groupby('ticker',sort=True):
        bars = ((ts.isoformat(timespec='seconds'),float(o),float(c),int(y),float(v))
                for _,ts,o,c,y,v in piece.itertuples(index=False,name=None))
        daily = days[i,t]
        adjustable = witness(daily,orders[i,t],bars,t,cells)
        papers[t] = paper(daily,adjustable)
    need(sorted(papers)==NAMES,'basket')
    ratios = [float(sum(Fraction(p[k],p[0]) for p in papers.values())*100/17) for k in (1,2,3)]
    dd = [float(sum(p[k] for p in papers.values())*100/17) for k in (4,5,6)]
    for p in papers.values():
        p[4:] = list(map(float,p[4:]))
    return dict(papers=papers,days=ratios,dd=dd,cells=list(map(len,cells)),
                partitions=[partitions(cells[:6]),partitions(cells[6:])])


def positions(source,i):
    record = source.manifest(124,reader.IDS[i])['artifacts']['positions']
    meta = source.meta[124]
    path = reader.run_path(meta['root'],record['path'])
    digest = record['sha256']
    need(type(digest) is str and len(digest)==64 and meta['sha'].get(path,digest)==digest,'evidence')
    raw = source.read(path,digest)
    cols,types = record['columns'],record['dtypes']
    need(len(cols)==len(types)==len(set(cols)) and set(POS)<=set(cols),'position columns')
    frame = pd.read_parquet(io.BytesIO(raw),columns=POS)
    need(len(frame)==record['rows'] and list(frame)==POS and
         list(map(str,frame.dtypes))==[types[cols.index(k)] for k in POS],'positions schema')
    return frame


def process(hashes):
    read(STATE.parent/'kartochki'/'REVISION_HOLD_BOUND.md',CARD)
    pair = reader.decode(read(STATE/'revision_market_compare_01.json',PAIR))
    need(pair['stage']=='A' and pair['status']=='PASS','A compare')
    base = STATE/'revision_market_check_02'
    manifest,h,j = publication(base,'A','independent')
    hashes.update(manifest=h,journal=j)
    need(h==pair['check_sha256'] and len(pair['journals'])==2 and j==pair['journals'][1],'A binding')
    frames = []
    for k in ('D','T'):
        name = k+'.parquet'
        digest = manifest['sha256'][name]
        need(type(digest) is str and len(digest)==64,'A hash')
        hashes[name] = digest
        raw = read(base/name,digest)
        frames.append(pd.read_parquet(io.BytesIO(raw),columns=COLS[k],filters=[('i','in',[0,1])]))
    days,orders,dates = panels(*frames)
    source = reader.Reader(STATE.parents[3],lambda *_:None)
    hashes['C124'] = source.inputs
    source.metadata(124)
    need(source.meta[124]['checks'],'reference checks')
    results = {}
    fixed = None
    for i in (0,1):
        grid = raw_grid(positions(source,i),dates)
        need(all(manifest['inputs'][path]==sha for path,sha in source.inputs.items()),'A provenance')
        market = grid.drop(columns='position')
        if fixed is not None:
            need(fixed.equals(market),'market grid')
        else:
            fixed = market
        obj = family(i,grid,days,orders)
        close(obj['days'][0],REFERENCE[i][0])
        close(obj['dd'][0],REFERENCE[i][1])
        results['S'+str(5+i)] = obj
    return results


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
        def record(status,i,**detail):
            raw = encode(dict(status=status,i=i,**detail))
            need(log.write(raw)==len(raw),'journal')
            os.fsync(log.fileno())

        hashes = dict(contract=CARD,comparison=PAIR,reader=READER)
        pending = {0,1}
        for i in (0,1):
            record('START',i,role='independent',inputs=hashes)
        try:
            sync_directory(STATE)
            sync_directory(target)
            hashes['code'] = sha256(read(Path(__file__).resolve())).hexdigest()
            hashes['verify'] = sha256(read(Path(VERIFIER).resolve())).hexdigest()
            read(Path(reader.__file__).resolve(),READER)
            data = encode(process(hashes))
            with (target/'result.json').open('xb') as f:
                need(f.write(data)==len(data),'result')
                f.flush()
                os.fsync(f.fileno())
            sync_directory(target)
            digest = sha256(data).hexdigest()
            read(target/'result.json',digest)
            for i in (0,1):
                record('SUCCESS',i,sha256=digest,inputs=hashes)
                pending.remove(i)
        except BaseException as exc:
            status = 'ERROR' if isinstance(exc,Exception) else 'INTERRUPTED'
            for i in sorted(pending):
                record(status,i,error=type(exc).__name__,inputs=hashes)
            raise


if __name__=='__main__':
    need(len(sys.argv)==1,'no arguments')
    run()
