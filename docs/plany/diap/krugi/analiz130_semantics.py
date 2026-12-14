"""Attribute verified C130 records. No alternative exposures or reconstructed signals."""
from collections import Counter,defaultdict
import json
import pandas as pd
from retro_books import check,match,BEGIN,END,TOL

import math

LABELS = {'S5-1':['HOME-S5','PRICE-S5','SIZE-S5','TOTAL-S5','REF118-S5'],
          'S6-1':['UP-S6','ORDER-S6','BIG-S6','COUNT-S6','REF118-S6'],
          'S6-2':['DISCOUNT-S6','MAJ-S6','REF118-S6']}
NESTED = {'HOME-S5','PRICE-S5','SIZE-S5','UP-S6','ORDER-S6','DISCOUNT-S6'}


def money(t,deals,events,features):
    ledger = t['ledger']
    buys = {(r.ticker,r.timestamp):r for r in ledger.itertuples() if r.x}
    exits = {r.source_id:r for r in ledger.itertuples() if not r.x}
    chosen = set(t['best5_selected'].trade_id)
    days = t['dni'].loc[t['dni'].den.between(BEGIN,END)].copy()
    rate = t['rate'].set_index('date').rate.reindex(sorted(days.den.unique()))
    costs = rate*rate.index.to_series().diff().dt.days.fillna(1.)/365
    days['cost'] = days.den.map(costs)*days.eksp
    check(days.cost.notna().all(),'rate availability')
    groups = {k:v.set_index('den').sort_index() for k,v in days.groupby('ticker')}
    record = {}
    for r in deals.itertuples():
        k = r.ticker,r.date
        check(k not in record,'same-date reuse')
        entry = buys.pop((r.ticker,r.vhod))
        kind = 'd' if events[entry.source_id].reason=='day' else 'e'
        sale = exits.pop(entry.source_id,None)
        check((sale is None and pd.isna(r.vyhod)) or (sale and sale.timestamp==r.vyhod),'sale identity')
        last = END if sale is None else sale.timestamp.normalize()
        z = groups[r.ticker].loc[r.date:last]
        match(z.net.sum(),r.rezultat,'campaign net')
        cost = float(z.cost.sum())
        key = 'money/'+kind+'/'+(sale.reason if sale else 'open')
        part = features.setdefault(key,[0,0.,0.,0.,0.])
        for i,v in enumerate([1,r.rezultat,float(z.komissiya.sum()),cost,r.rest]):
            part[i] += v
        record[k] = (kind,r.vhod,r.rezultat,r.rest,r.rezultat-cost,int(r.trade_id in chosen))
    check(not buys and not exits,'ledger coverage')
    match(sum(v[4] for v in record.values()),days.net.sum()-days.cost.sum(),'X')
    return record


def inspect(t,deals,name,detail):
    features = detail['features'] = {}
    events = {e.source_id:e for e in t['events'].itertuples()}
    records = money(t,deals,events,features)
    if name in ('S5-1','REF118-S5'):
        sums = [0.,0.]
        for row in t['dni'].itertuples():
            if BEGIN<=row.den<=END:
                dd = detail['daily']['drawdowns'][row.ticker]
                if dd['start']<str(row.den.date())<=dd['end']:
                    sums[int((row.ticker,row.den) not in records)] += row.net
        features['dd_stage'] = sums
    if name=='S6-2':
        batches = Counter(d for (_,d),r in records.items() if r[0]=='d')
        features.update(Counter(f'batch/{n}' for n in batches.values()))
    if name in ('ORDER-S6','DISCOUNT-S6'):
        audit = {(r.ticker,r.bar):r.detail for r in t['audit'].itertuples()}
        cells = Counter()
        for e in events.values():
            if e.reason!='day' or not BEGIN<=e.signal_date<=END:
                continue
            v = json.loads(audit[e.ticker,e.bar])
            if name=='ORDER-S6':
                def sign(a,b):
                    return int(a>b)-int(a<b)
                u,z = v['up'],v['down']
                cells[f"flow/{sign(u[0],z[0])}/{sign(float.fromhex(u[1]),float.fromhex(z[1]))}"] += 1
            else:
                g = v['peers']
                skew = math.fsum(float.fromhex(x) for _,x,_ in g)/len(g)>.5
                maj = 2*sum(vote for _,_,vote in g)>len(g)
                cells[f"skew/{int(skew)}/{int(maj)}"] += 1
        features.update(cells)
    held = {ticker:set(group.loc[group.position>0,'bar'].astype(int))
            for ticker,group in t['positions'].groupby('ticker')}
    sold = {(r.ticker,r.timestamp.normalize()):r.bar for r in t['ledger'].itertuples() if not r.x}
    kind = 'd' if name.endswith('S6') or name.startswith('S6-') else 'e'
    signals = {(e.ticker,e.signal_date):e.bar for e in events.values()
               if (e.reason=='day')==(kind=='d') and BEGIN<=e.signal_date<=END}
    purchases = {k for k,v in records.items() if v[0]==kind}
    check(purchases<=signals.keys(),'unlinked purchase')
    return dict(records=records,signals=signals,held=held,sold=sold,purchases=purchases)


def direct(a,b):
    out = set()
    for k in a['purchases']-b['signals'].keys():
        i = a['signals'][k]
        if all(i not in x['held'][k[0]] and x['sold'].get(k,i+1)>i for x in (a,b)):
            out.add(k)
    return out


def split(a,b,different):
    groups = {}
    nil = ('-',None,0.,0.,0.,0)
    for p in sorted(a.keys()|b.keys()):
        l,r = a.get(p,nil),b.get(p,nil)
        if p in a and p in b:
            typ = 'same' if l[1]==r[1] else ('direct' if p in different else 'other')
        else:
            typ = 'direct' if p in different else 'other'
        key = '/'.join([l[0],r[0],typ])
        g = groups.setdefault(key,[0,0.,0.,0.,0.,0.,0.,0,0])
        g[0] += 1
        for i in range(2,6):
            g[i*2-3] += l[i]
            g[i*2-2] += r[i]
    for j,book in enumerate((a,b)):
        for i in range(2,6):
            match(sum(g[i*2-3+j] for g in groups.values()),sum(v[i] for v in book.values()),'split')
    return groups


def effects(k,data):
    a = data[k]
    groups,parts = {'SELF':a['purchases']},{}
    for label in LABELS[k]:
        b = data[label]
        left,right = direct(a,b),direct(b,a)
        if label not in NESTED:
            groups[label+'/a'] = left
        else:
            check(not left,'nesting '+label)
        if label!='REF118-S6':
            groups[label+'/b'] = right
        parts[label] = split(a['records'],b['records'],left|right)
    return dict(support={k:sorted([t,str(d.date())] for t,d in v) for k,v in groups.items()},split=parts)
