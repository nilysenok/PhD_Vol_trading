"""Unattainable upper bound, conditioned on fixed REF purchases. No strategy calls."""
from collections import defaultdict
from datetime import datetime, date, timezone
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
import revision_market_author_io as archive
import revision_market_verify as verification

CARD = '681fc6b1ab3f6f04d10655b4d31870458cbcb1c131a070f1a41cb643e467e974'
COMPARE = 'a749ba98357b8b7bc960c06bc0252f1ed1b19e2e08479181ea77bd66986f4219'
STATE = verification.STATE
TICKERS = tuple(archive.BASKET)
PROJECTION = {'D':['i','t','d','exp','net'],'T':['i','t','entry','exit','net']}
TARGET = [(56.259832958422166,-4.932511002586291),(55.887028891073584,-4.315125178115217)]
EPS = Fraction(2,10**12)
FEE = .0005


def guard(ok,reason):
    if not ok:
        raise ValueError(reason)


def close(x,y):
    guard(math.isfinite(x) and math.isfinite(y) and abs(x-y)<=2e-12,'money mismatch')


def sha(buf):
    return hashlib.sha256(buf).hexdigest()


def load(hashes):
    evidence = json.loads(verification.read(STATE/'revision_market_compare_01.json',COMPARE))
    guard(evidence['stage']=='A' and evidence['status']=='PASS','A')
    source = STATE/'revision_market_author_01'
    meta,manifest,journal = verification.publication(source,'A','author')
    hashes.update(compare=COMPARE,manifest=manifest,journal=journal)
    guard(manifest==evidence['author_sha256'] and journal==evidence['journals'][0],'binding')
    frames = {}
    for letter,fields in PROJECTION.items():
        name = letter+'.parquet'
        digest = meta['sha256'][name]
        guard(isinstance(digest,str) and len(digest)==64,'A hash')
        raw = verification.read(source/name,digest)
        hashes[name] = digest
        frames[letter] = pd.read_parquet(io.BytesIO(raw),columns=fields,filters=[('i','in',[0,1])])
    return validate(frames)


def timestamp(value):
    dt = datetime.fromisoformat(value)
    guard(dt.tzinfo is None and dt.isoformat(timespec='seconds')==value
          and '2015-01-01'<=value[:10]<='2021-12-30','time')
    return pd.Timestamp(dt)


def validate(frames):
    for k,b in frames.items():
        guard(list(b)==PROJECTION[k] and b.i.dtype.kind in 'iu' and not b.isna().any().any(),'fields')
        idx = pd.MultiIndex.from_frame(b.iloc[:,:3])
        guard(idx.is_unique and idx.is_monotonic_increasing,'order')
        guard(b.net.dtype.kind=='f' and b.net.dtype.itemsize==8 and np.isfinite(b.net).all(),'net')
        guard(set(b.i)=={0,1} and set(b.t)<=set(TICKERS),'IDs')
    D,T = frames['D'],frames['T']
    guard(dict(T.i.value_counts())=={0:973,1:844},'trades')
    dates = sorted(D.d.unique())
    guard(len(TICKERS)==17 and len(dates)==1765 and len(D)==2*17*len(dates),'grid')
    guard(all(date.fromisoformat(d).isoformat()==d and '2015-01-01'<=d<='2021-12-30'
              for d in dates),'D dates')
    guard(D.exp.between(0,1).all(),'exposure')
    series = {}
    for key,b in D.groupby(['i','t'],sort=False):
        guard(b.d.tolist()==dates,'ticker dates')
        series[key] = (b.net.tolist(),b.exp.gt(0).tolist())
    orders = defaultdict(list)
    for i,t,e,x,v in T.itertuples(index=False,name=None):
        buy,sell = timestamp(e),timestamp(x)
        guard('18:20:00'<=e[11:]<'19:00:00' and e[:10]<x[:10],'T clock')
        prev = orders[i,t]
        guard(not prev or prev[-1][1].date()<buy.date(),'re-entry')
        prev.append((buy,sell,v))
    return dates,series,orders


def validate_positions(b):
    times = pd.DatetimeIndex(b.vremya)
    guard(len(times)>0 and times.tz is None and not times.hasnans and
          times[0]>=pd.Timestamp('2014-01-01') and times[-1]<pd.Timestamp('2021-12-31')
          and (np.diff(times.as_unit('ns').asi8)>=pd.Timedelta(minutes=10).value).all(),'raw time')
    vals = b[['open','close','div','position']].to_numpy(float)
    guard(np.isfinite(vals).all() and (vals[:,:2]>0).all() and b.position.isin([0,1]).all(),'raw values')
    weights = b.position.to_numpy(float)
    guard(not weights[times<pd.Timestamp('2015-01-01')].any() and weights[-1]==0,'boundary')
    return times,vals


def price_term(times,values,a,b):
    # The first eligible open cannot be earlier than the third bar.
    e = times[a]
    if e.year<2016 or e!=e.normalize()+pd.Timedelta(minutes=1100) or a+2>=b:
        return None
    if times[a+1]!=e+pd.Timedelta(minutes=10) or not (
            e+pd.Timedelta(minutes=20)<=times[a+2]<e+pd.Timedelta(minutes=40)):
        return None
    o,c = map(float,values[a,:2])
    p = -FEE+math.log(c/o)
    for k in (a+1,a+2):
        price,body,div = map(float,values[k,:3])
        p += math.log(price/c)+.87*div
        if k==a+1:
            p += math.log(body/price)
            c = body
    z = p-FEE
    guard(math.isfinite(z),'price term')
    return (e.year-2016)*2+int(c>=o),Fraction.from_float(z)


def reconcile(b,orders,net,active,indices,ticker,cells):
    times,values = validate_positions(b)
    transition = np.diff(np.r_[0.,values[:,3]])
    entries,exits = np.flatnonzero(transition>0),np.flatnonzero(transition<0)
    guard(len(entries)==len(exits)==len(orders),'transition count')
    days = times.strftime('%Y-%m-%d').to_numpy()
    observed = {d for d in np.unique(days) if d>='2015-01-01'}
    guard(observed<=indices.keys(),'unknown date')
    cash = defaultdict(list)
    inside = set()
    changed = {}
    for a,h,(e,x,v) in zip(entries,exits,orders):
        guard(times[a]==e and times[h]==x,'pairing')
        first,last = indices[days[a]],indices[days[h]]
        guard(first<last and active[first] and active[last],'missing entry or exit activity')
        close(math.fsum(net[first:last+1]),v)
        inside.update(range(first,last+1))
        for j in range(a,h+1):
            o,c,dv = map(float,values[j,:3])
            term = 0. if j==a else math.log(o/float(values[j-1,1]))+.87*dv
            if j<h:
                term += math.log(c/o)
            if j==a or j==h:
                term -= FEE
            cash[indices[days[j]]].append(term)
        eligible = price_term(times,values,a,h)
        if eligible is not None:
            slot,z = eligible
            cells[slot].add((days[a],ticker))
            for k in range(first,last+1):
                changed[k] = z if k==first else 0
    for j,value in enumerate(net):
        guard(active[j]==(j in cash),'active')
        if j not in inside or j not in cash:
            guard(value==0 and not active[j],'unobserved')
        close(value,math.fsum(cash.get(j,())))
    return changed,observed


def limits(net,active,changed):
    guard(len(active)==len(net) and any(active),'denominator')
    sums = [Fraction(0)]*3
    peaks = [None]*3
    dd = [Fraction(0)]*3
    wins = [0]*3
    for j,y in enumerate(net):
        raw = Fraction.from_float(float(y))
        upper = max(raw,(raw+changed[j])/2) if j in changed else raw
        careful = upper+EPS if j in changed else raw
        for k,x in enumerate((raw,upper,careful)):
            if active[j]:
                wins[k] += int(x>=0 if k==2 and j in changed else x>0)
            sums[k] += x
            if peaks[k] is None or peaks[k]<sums[k]:
                peaks[k] = sums[k]
            dd[k] = min(dd[k],sums[k]-peaks[k])
    guard(wins==sorted(wins) and dd==sorted(dd),'monotonicity')
    return [int(sum(active)),*wins,*dd]


def partitions(cells):
    guard(len(cells)==6,'cells')
    good = 0
    for mask in range(1,63,2):
        sides = [set(),set()]
        for bit,cell in enumerate(cells):
            sides[(mask>>bit)&1].update(cell)
        good += all(len({d for d,_ in side})>=20 and len({t for _,t in side})>=5 for side in sides)
    return good


def book(i,positions,panel):
    dates,series,orders = panel
    indices = {d:j for j,d in enumerate(dates)}
    cells = [set() for _ in range(12)]
    papers = {}
    seen = set()
    guard(not positions.ticker.isna().any() and set(positions.ticker)==set(TICKERS),'basket')
    for t,b in positions.groupby('ticker',sort=True):
        net,active = series[i,t]
        changed,observed = reconcile(b,orders[i,t],net,active,indices,t,cells)
        seen.update(observed)
        papers[t] = limits(net,active,changed)
    guard(seen==set(dates),'raw calendar')
    days = [float(sum(Fraction(p[k],p[0]) for p in papers.values())*100/17) for k in (1,2,3)]
    dd = [float(sum(p[k] for p in papers.values())*100/17) for k in (4,5,6)]
    close(days[0],TARGET[i][0])
    close(dd[0],TARGET[i][1])
    out = {t:p[:4]+list(map(float,p[4:])) for t,p in papers.items()}
    return dict(papers=out,days=days,dd=dd,cells=list(map(len,cells)),
                partitions=[partitions(cells[:6]),partitions(cells[6:])])


def sync(f,b):
    guard(f.write(b)==len(b),'write')
    f.flush()
    os.fsync(f.fileno())


def main():
    directory = STATE/'revision_hold_bound_author_01'
    guard(STATE.resolve()==STATE,'output directory')
    publish(directory)


def publish(directory):
    directory.mkdir(exist_ok=False)
    hashes = {}
    pending = set()
    with (directory/'journal.jsonl').open('xb') as f:
        def log(i,status,**kw):
            item = dict(i=i,status=status,utc=datetime.now(timezone.utc).isoformat(),
                        card=CARD,hashes=hashes,**kw)
            sync(f,(json.dumps(item,sort_keys=True)+'\n').encode())
        try:
            for i in [0,1]:
                log(i,'START')
                pending.add(i)
            for src in (__file__,archive.__file__,verification.__file__):
                path = Path(src).resolve()
                hashes[path.name] = sha(verification.read(path))
            verification.read(STATE.parent/'kartochki/REVISION_HOLD_BOUND.md',CARD)
            panel = load(hashes)
            reader = archive.Archive(124,hashes)
            guard(reader.ref,'REF binding')
            results = {}
            for i,s in enumerate(('S5','S6')):
                positions = reader.tables(i,prices_only=True)['positions']
                results[s] = book(i,positions,panel)
                del positions
            payload = json.dumps(results,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
            with (directory/'result.json').open('xb') as out:
                sync(out,payload)
            for i in [0,1]:
                log(i,'SUCCESS',sha256=sha(payload))
                pending.remove(i)
        except BaseException as e:
            status = 'INTERRUPTED' if isinstance(e,(KeyboardInterrupt,SystemExit)) else 'ERROR'
            for i in sorted(pending):
                log(i,status,reason=type(e).__name__)
            raise


if __name__=='__main__':
    main()

