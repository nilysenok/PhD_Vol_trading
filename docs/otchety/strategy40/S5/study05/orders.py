"""Three separate booking keys per paper-day. No reclassification of a failed first order."""
from collections import defaultdict
from datetime import datetime
from math import fsum
import pandas as pd
from candidate.agreement import part
from candidate.numbers import near,require


def positions(book):
    """Accepted fills only. Failed day bookings are released before the next date."""
    orders = {}
    busy = defaultdict(list)
    trades = {(t.ticker,t.vhod):t for t in book['trades'].itertuples()}
    require(len(trades)==len(book['trades']),'duplicate trades')
    for item in book['requests'].itertuples():
        key = item.ticker,item.known.date().isoformat(),item.kind
        require(key not in orders,'duplicate order')
        trade = None
        if pd.notna(item.entry):
            trade = trades.pop((item.ticker,item.entry))
            require(trade.vyhod==item.exit or pd.isna(item.exit) and pd.isna(trade.vyhod),'execution clocks')
            until = datetime.max if pd.isna(trade.vyhod) else trade.vyhod.to_pydatetime()
            busy[item.ticker].append((item.known.to_pydatetime(),until))
        orders[key] = item,trade
    require(not trades,'missing order')
    return orders,{p:sorted(steps) for p,steps in busy.items()}


def ranks(table):
    ordered=sorted(table['trades'].itertuples(),key=lambda x:(-x.rezultat,x.vhod,x.ticker))
    keys=[(r.ticker,r.vhod) for r in ordered]
    return {pct:set(keys[:max(1,round(len(keys)*(pct/100)))]) for pct in (1,5,10)}


def change(tables,a,b):
    def orders(k):
        return positions(tables[k])[0]
    left,right = orders(a),orders(b)
    ranks_a,ranks_b=ranks(tables[a]),ranks(tables[b])
    shifts = defaultdict(list)
    for key in sorted(left.keys()|right.keys()):
        l,x = left.get(key,(None,None))
        r,y = right.get(key,(None,None))
        if not x and not y:
            continue
        if x and y:
            same = x.vhod==y.vhod and (x.vyhod==y.vyhod or pd.isna(x.vyhod) and pd.isna(y.vyhod))
            state = 'COMMON' if same else 'MOVED'
            if same:
                near(x.rezultat,y.rezultat)
        else:
            state = 'ADDED' if x else 'LOST'
        name = (part(key[1]),key[2],state,l.result if l else 'NO_ORDER',r.result if r else 'NO_ORDER')
        by_rank=[]
        for pct in (1,5,10):
            yes=bool(x and (x.ticker,x.vhod) in ranks_a[pct])
            no=bool(y and (y.ticker,y.vhod) in ranks_b[pct])
            exclusive=(x.rezultat if yes and not y else 0.)-(y.rezultat if no and not x else 0.)
            common=(x.rezultat if yes and y else 0.)-(y.rezultat if no and x else 0.)
            by_rank.extend((int(yes),int(no),int(yes!=no and bool(x and y)),exclusive/17,common/17))
        shifts[name].append((key[1],key[0],x.rezultat if x else 0.,y.rezultat if y else 0.,*by_rank))
    rows = []
    for (region,kind,state,q,z),values in shifts.items():
        left_sum,right_sum = [fsum(v[j] for v in values)/17 for j in (2,3)]
        rows.append((region,kind,state,q,z,len(values),len({v[0] for v in values}),
            len({v[1] for v in values}),left_sum,right_sum,left_sum-right_sum,
            *(sum(v[i] for v in values) if (i-4)%5<3 else fsum(v[i] for v in values) for i in range(4,19))))
    extra=[f'{field}_{n}' for n in (1,5,10) for field in ('out_a','out_b','different','out_unique','out_common')]
    return pd.DataFrame(rows,columns='part kind state left right n dates tickers plus minus net'.split()+extra)


def combine(tables,name):
    """E_name versus the two isolated constituents together, by exact fill key."""
    baseline = {}
    for book in [name,'E_REF']:
        part_book = positions(tables[book])[0]
        require(not baseline.keys()&part_book.keys(),'ambiguous constituents')
        baseline.update(part_book)
    joined = positions(tables['E_'+name])[0]
    require(set(joined)==set(baseline),'altered opportunity set')
    bins = defaultdict(list)
    for key in sorted(joined):
        l,x = joined[key]
        r,y = baseline[key]
        if x and y:
            require(x.vhod==y.vhod,'entry shift')
            near(x.rezultat,y.rezultat)
        group = (part(key[1]),key[2],l.result,r.result)
        bins[group].append((key[0],key[1],float(x.rezultat if x else 0.)-float(y.rezultat if y else 0.)))
    return pd.DataFrame([(r,kind,a,b,len(q),len({v[1] for v in q}),len({v[0] for v in q}),
                           fsum(v[2] for v in q)/17) for (r,kind,a,b),q in bins.items()],
                        columns='part kind combined alone n dates tickers net'.split())
