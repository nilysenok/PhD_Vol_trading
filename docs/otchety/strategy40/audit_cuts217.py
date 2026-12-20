"""Reconcile multi-session S2 books, one complete series on the development calendar."""
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_cuts189 import cuts
from audit_reversal import HERE, ledger, registry, require, signed, trace

CASES = ('base','b7','late','joint','b12')


def stress(net,dates):
    """Keep booked money at its settlement date, including positions spanning 2018."""
    require(len(net)==len(dates) and net.dtype==np.int64 and net.ndim==2,'money')
    early = dates<np.datetime64('2019-01-01')
    require(early.any() and not early.all(),'halves')
    rec = cuts(net,dates)
    keep = ~np.isin(dates, np.asarray(rec['days'],dtype='datetime64[D]'))
    require(len(dates)-keep.sum()==3,'date identity')
    daily = net.sum(axis=1)
    no_dates = int(np.sort(daily)[:-3].sum())
    require(sum(rec['both'])==no_dates,'booked dates')
    contributions = net[keep].sum(axis=0)
    require(sum(rec['stock'])==no_dates-max(contributions),'single stock')
    for i,mask in enumerate((early,~early)):
        sums = net[keep&mask].sum(axis=0)
        require(rec['both'][i]-rec['stock'][i]==sums[rec['leader']],'double subtraction')
    return dict(cents=int(daily.sum()),raw=[int(daily[m].sum()) for m in (early,~early)],**rec)


def cohorts(series):
    for modes in (('joint',), CASES[:4], CASES):
        for field in ('raw','both','stock'):
            groups = {}
            for label,bundle in series.items():
                if all(min(bundle[mode]['own'][field])>0 for mode in modes):
                    groups.setdefault(tuple(bundle[mode]['signature'] for mode in modes),[]).append(label)
            labels = [tag for members in groups.values() for tag in members]
            superior = [k for k in labels if all(min(series[k][m]['delta'][field])>0 for m in modes)]
            yield dict(modes=modes,field=field,passed=sorted(labels),different=len(groups),
                       also_vs_control=sorted(superior))


def scope(stop):
    require(stop>=217 and (stop-217)%40==0,'complete multi-session series')
    return stop-39, 3*(stop-57)


def purchases(book):
    """Compare filled orders at the same time and stock independently of their size."""
    bought = book[book['q']>0]
    cells = {(int(r['day']),int(r['j']),int(r['buy'])) for r in bought}
    require(len(cells)==len(bought),'duplicate purchase')
    return cells


def overlap(keys,groups):
    by_orders = {}
    for k in keys:
        by_orders.setdefault(tuple(sorted(groups[k])),[]).append(k)
    observed = set().union(*(groups[k] for k in keys))
    common = set.intersection(*(groups[k] for k in keys)) if keys else set()
    return dict(total=sum(len(groups[k]) for k in keys),distinct=len(observed),shared=len(common),
                groups=[dict(keys=v,orders=len(k)) for k,v in by_orders.items()])


def audit(emit,pin,stop=217):
    first_round,candidates=scope(stop)
    raw = signed(HERE/f'reversal{stop}_01.jsonl',pin)
    rows = [json.loads(r) for r in raw.splitlines()]
    require(rows[0]['last']==stop and rows[-1]['event']=='PASS' and
            rows[-1]['tests']==candidates+3,'receipt')
    earlier = {r['key']:r['results'] for r in rows if r['event']=='CHECKED'}
    require(len(earlier)==candidates,'earlier candidates')
    outcomes,groups = {},{}
    for n,r,journal,source in registry(stop):
        if n<first_round:
            continue
        folder,pins = trace(r,journal,source)
        emit('SOURCE',n=n,id=folder.name,pins=pins)
        def load(name):
            return BytesIO(signed(folder/name,pins[name]))
        report = json.loads(load('summary.json').read())
        require(report['number']==n and [p[0] for p in report['pairs']]==list('ABC'),'candidate list')
        with np.load(load('signals.npz'),allow_pickle=False) as signals:
            dates = signals['days'].astype('datetime64[D]')
        require(len(dates)==1709 and np.all(dates[1:]>dates[:-1]) and
                str(dates[0])=='2015-03-27' and str(dates[-1])=='2021-12-30','calendar')
        for mode in CASES:
            with np.load(load(mode+'.npz'),allow_pickle=False) as b:
                for key,peer,offset in report['pairs']:
                    label = str(n)+key
                    stats = report['scenarios'][mode]['arms']
                    book = b[key]
                    own,mask = ledger(book,len(dates))
                    if mode=='base':
                        groups[label]=purchases(book)
                    control,_ = ledger(b[peer],len(dates))
                    for money,tag in ((own,key),(control,peer)):
                        require(round(stats[tag]['net']*100)==money.sum(),'published cash')
                    first = stress(own,dates)
                    if mode!='b12':
                        known = earlier[label][mode]
                        require(first['raw']==[known['first'],known['second']] and
                                known['no_top3']==sum(first['both']),'prior agreement')
                    # Contrast is unadjusted cash with its own concentration mask.
                    # It does not replace any statistical test or a required economic margin.
                    record = dict(peer=peer,offset=offset,own=first,delta=stress(own-control,dates),
                                  signature=sha256(own.tobytes()+mask.tobytes()).hexdigest())
                    outcomes.setdefault(label,{})[mode] = record
                    emit('DETAIL',key=label,mode=mode,**record)
    require(len(outcomes)==120 and all(set(v)==set(CASES) for v in outcomes.values()),'coverage')
    for record in cohorts(outcomes):
        emit('COHORT',**record,purchases=overlap(record['passed'],groups),
             superior_purchases=overlap(record['also_vs_control'],groups))


if __name__=='__main__':
    target,pin = sys.argv[1:]
    match=re.fullmatch(r'cuts([1-9]\d+)_\d\d.jsonl',target)
    require(match and re.fullmatch('[a-f0-9]{64}',pin),'scope')
    stop=int(match[1])
    start,_=scope(stop)
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            record = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(record,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',prior=pin,rounds=[start,stop],cases=CASES,
            code={p:sha256((HERE/p).read_bytes()).hexdigest() for p in
                  (Path(__file__).name,'audit_cuts189.py','audit_reversal.py')})
        try:
            audit(log,pin,stop)
            log('PASS',comparisons=600)
        except BaseException as e:
            log('ERROR',description=str(e)[:200])
            raise
