"""Attribute verified C128 records. No alternative exposures or reconstructed signals."""
from collections import Counter,defaultdict
import json
import pandas as pd
from retro_books import check,match,BEGIN,END,TOL

LABELS = {'S5-1':['REF118-S5','LOSS-S5'],'S5-2':['REF118-S5','REVERSE-S5','NEUTRAL-S5'],
          'S6-1':['REF118-S6','ALL-S6','BROAD-S6']}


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
    state = {(r.ticker,r.bar):r.reason for r in t['decisions'].itertuples()}
    free = {(e.ticker,e.signal_date):state[e.ticker,e.bar] for e in events.values()
        if e.reason!='day' and state[e.ticker,e.bar] in ('loss','conflict','selected')}
    warnings,edges,day = {},defaultdict(dict),{}
    pos = {k:v.reset_index(drop=True) for k,v in t['positions'].groupby('ticker')}
    grid = {k:pd.DatetimeIndex(v.vremya) for k,v in pos.items()}
    buys = {r.source_id:r for r in t['ledger'].itertuples() if r.x}
    sales = {(r.ticker,r.bar):buys[r.source_id] for r in t['ledger'].itertuples() if not r.x}
    sold = {(t,grid[t][i].normalize()):i for t,i in sales}
    degrees = Counter()
    count = Counter()
    for r in t.get('audit',pd.DataFrame()).itertuples():
        ticker,i = r.ticker,r.bar
        d = grid[ticker][i].normalize()
        if not BEGIN<=d<=END:
            continue
        k = ticker,d
        v = json.loads(r.detail)
        if r.kind=='memory':
            j = v['sale']
            if j>=0:
                e = sales[ticker,j]
                when = grid[ticker][j].normalize()
                warnings[k] = e.timestamp.normalize(),e.price,when
            age = -1 if j<0 else (d-when).days
            count[f'memory/{age}/{free[k]}'] += 1
        elif r.kind=='pair':
            age = (d-pd.Timestamp(v['day'])).days if v['day'] else -1
            flag = 'y' if v['winner'] else 'n'
            count[f'pair/{age}/{flag}'] += 1
            if v['winner']:
                for a,b in ((ticker,v['other']),(v['other'],ticker)):
                    degrees[a,d] += 1
                    edges[a,d][b] = v['winner']
        else:
            check(r.kind=='day','kind')
            st = v['status']
            reason = state[ticker,v['last']] if st in ('recovery','immediate') else 'none'
            count['day/'+str(len(v['group']))+'/'+st+'/'+reason] += 1
            day[k] = i,len(v['group'])*2<=len(pos)-1
    if name in ('S5-2','REVERSE-S5','NEUTRAL-S5'):
        for k in free:
            count['degree/'+str(degrees[k])] += 1
        totals = Counter(d for t,d in free)
        excluded = Counter(d for (t,d),why in free.items() if why=='conflict')
        for d,n in totals.items():
            count[f'batch/{n}/{excluded[d]}'] += 1
    features.update(count)
    # Keep only sparse held bars and sale indices when needed for the intraday comparison.
    held = {t:set(v.index[v.position>0]) for t,v in pos.items()} if name.endswith('S6') or name=='S6-1' else {}
    return dict(records=records,free=free,warnings=warnings,edges=edges,day=day,held=held,sold=sold)


def direct(k,label,a,b):
    common = a['free'].keys()&b['free'].keys()
    buys,other = a['records'],b['records']
    if k=='S5-1' and label=='LOSS-S5':
        return {p for p in common if p in a['warnings'] and p in b['warnings']
                and p in buys and b['free'][p]=='loss'}
    out = set()
    for p in common:
        if not ((p in buys and b['free'][p]!='selected') or (p in other and a['free'][p]!='selected')):
            continue
        if k=='S5-2' and label!='REF118-S5':
            l,r = a['edges'][p],b['edges'][p]
            if not any(l[x]!=r[x] for x in l.keys()&r.keys()):
                continue
        out.add(p)
    return out


def daytime(a,b,label):
    out,extra = set(),set()
    if label!='REF118-S6':
        check(a['day']==b['day'],'initial daytime universe')
    for p,(i,narrow) in a['day'].items():
        if any(i in v['held'][p[0]] or v['sold'].get(p,i+1)<=i for v in (a,b)):
            continue
        left,right = [v['records'].get(p,('-',None)) for v in (a,b)]
        l,r = [v[1] if v[0]=='d' else None for v in (left,right)]
        if l!=r:
            out.add(p)
            if (label=='ALL-S6' and narrow and r is not None) or (
                label=='BROAD-S6' and l is not None and r is not None):
                extra.add(p)
    return out,extra


def split(a,b,different):
    groups = {}
    nil = ('-',None,0.,0.,0.,0)
    for p in sorted(a.keys()|b.keys()):
        l,r = a.get(p,nil),b.get(p,nil)
        if p in a and p in b:
            typ = 'same' if l[1]==r[1] else 'diff'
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
    groups,parts = {},{}
    for label in LABELS[k]:
        b = data[label]
        if k=='S6-1':
            keys,extra = daytime(a,b,label)
            if label!='REF118-S6':
                groups['BOTH' if label=='BROAD-S6' else 'NARROW'] = extra
        else:
            keys = direct(k,label,a,b)
            if label=='LOSS-S5':
                groups['SAME'] = {p for p in keys if a['warnings'][p]==b['warnings'][p]}
        groups[label] = keys
        parts[label] = split(a['records'],b['records'],keys)
    return dict(support={k:sorted([t,str(d.date())] for t,d in v) for k,v in groups.items()},split=parts)
