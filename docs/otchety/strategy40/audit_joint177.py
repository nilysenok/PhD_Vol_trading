"""Describe overlapping S2 executions across four published scenarios. Never create an order."""
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import sys

import numpy as np

from audit_overlap import fills, keys
from audit_reversal import HERE, ledger, registry, require, signed, trace

MONEY = '09aaf8977111c618b96f0ff1091da467822c59ff9be03324064edbce6212a033'
OVERLAP = '82da4ba9b0bf7f926de3923442af7653077d5b051de06d13cdb1a0f1c93b1b2b'
TESTS = ('base','b7','late','joint')


def cuts(net,days):
    daily = net.sum(axis=1)
    best = np.argsort(-daily,kind='stable')[:3]
    keep = np.ones(len(days),dtype=bool)
    keep[best] = False
    by_name = net[keep].sum(axis=0)
    early = days<np.datetime64('2019-01-01')
    return dict(days=[str(days[i]) for i in best],rest=int(by_name.sum()),
                early=int(daily[keep & early].sum()),late=int(daily[keep & ~early].sum()),
                without_best_stock=int(by_name.sum()-max(by_name)))


def count_orders(book,tag,kind,scenario,raw,days):
    if kind=='legs':
        with np.load(raw(scenario+'_parts.npz'),allow_pickle=False) as f:
            names = sorted(t for t in f.files if t.startswith(tag))
            require(names==[tag+str(i) for i in range(len(names))],'parts')
            return fills(book,[f[t] for t in names],days)
    trades = book[book['q']>0]
    require(len(trades)>0 and not trades['partial'].any(),'unsupported split')
    return Counter(tuple(int(r[k]) for k in ('day','j','side','buy','sell','q'))+
                   (float(r['o']),float(r['x'])) for r in trades)


def audit(emit):
    money = [json.loads(x) for x in signed(HERE/'reversal177_01.jsonl',MONEY).splitlines()]
    overlap = [json.loads(x) for x in signed(HERE/'overlap177_01.jsonl',OVERLAP).splitlines()]
    require(money[-1]['event']==overlap[-1]['event']=='PASS' and overlap[-1]['counts']['pairs']==64620,
            'previous checks')
    records = {r['key']:r['results'] for r in money if r['event']=='CHECKED'}
    require(len(records)==360 and all(set(v)==set(TESTS) for v in records.values()),'scenarios')
    selected = {k:v for k,v in records.items() if all(r['no_top3']>0 for r in v.values())}
    require(all(int(k[:-1])>=138 for k in selected) and '152C' in selected,'series')
    cohort = {k for k,v in selected.items() if all(min(r['first'],r['second'])>0 for r in v.values())}
    emit('SCOPE',labels=sorted(selected),positive_halves=sorted(cohort))
    data = {s:{} for s in TESTS}
    for n,row,journal,folder in registry(177):
        labels = [str(n)+tag for tag in 'ABC' if str(n)+tag in selected]
        if not labels:
            continue
        root,pins = trace(row,journal,folder)
        emit('SOURCE',n=n,source=root.name,pins=pins)
        def raw(name):
            return BytesIO(signed(root/name,pins[name]))
        report = json.loads(raw('summary.json').read())
        with np.load(raw('signals.npz'),allow_pickle=False) as archive:
            days = archive['days'].astype('datetime64[D]')
        require(len(days)==1709 and np.all(days[1:]>days[:-1]) and str(days[-1])=='2021-12-30','dates')
        for scenario in TESTS:
            with np.load(raw(scenario+'.npz'),allow_pickle=False) as archive:
                for label in labels:
                    tag = label[-1]
                    book = archive[tag]
                    net,_ = ledger(book,len(days))
                    result = cuts(net,days)
                    base = selected[label][scenario]
                    require(net.sum()==base['cents'] and base['no_top3']==result['rest']
                            ==result['early']+result['late'],'cents')
                    positions = keys(book)
                    orders = count_orders(book,tag,report['spec'][tag][3],scenario,raw,len(days))
                    require(set(o[:3] for o in orders)==set(positions),'positions')
                    data[scenario][label] = positions,orders
                    emit('REST',scenario=scenario,label=label,**result)
    for scenario,items in data.items():
        require(set(items)==set(selected),'coverage')
        ref,orders = items['152C']
        groups = {}
        for label,(pos,actual) in items.items():
            groups.setdefault(frozenset(pos),[]).append(label)
            shared = pos.keys() & ref.keys()
            emit('AGAINST_152C',scenario=scenario,label=label,openings=len(pos),common=len(shared),
                 unmatched_net=sum(pos[k] for k in pos.keys()-shared),
                 orders=sum(actual.values()),same_orders=sum((actual&orders).values()))
        emit('GROUPS',scenario=scenario,groups=list(groups.values()),
             count_both_halves=sum(bool(cohort.intersection(g)) for g in groups.values()))


if __name__=='__main__':
    target, = sys.argv[1:]
    require(re.fullmatch(r'joint177_[0-9]{2}\.jsonl',target),'output')
    with (HERE/target).open('x') as out:
        def log(event,**fields):
            line = dict(event=event,calls=0,utc=datetime.now(timezone.utc).isoformat(),**fields)
            print(json.dumps(line,sort_keys=True,allow_nan=False),file=out,flush=True)
            os.fsync(out.fileno())
        log('START',money=MONEY,overlap=OVERLAP,code={p:sha256((HERE/p).read_bytes()).hexdigest()
            for p in (Path(__file__).name,'audit_reversal.py','audit_overlap.py')})
        try:
            audit(log)
            log('PASS')
        except BaseException as e:
            log('ERROR',error=str(e)[:200])
            raise
