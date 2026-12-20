"""Generated 53x55 panel only, explicit night events and day reservations."""
from datetime import timedelta
import numpy as np
import pandas as pd

from capital05_money import author, independent, cash, NIGHT, WEIGHT
from capital05_panel import frame
from conditional import intervals05, rights05
from conditional.independent05 import independent as single
from conditional.schedule05 import signal, normalize, index, prior, BAR
from r05_adapter import PAPERS, TRADE, require


def normalized(market):
    frame(market)
    def cents(v):
        require(abs(v-round(v,2))<=1.e-10,'artificial cent price')
        return round(v,2)
    bars = [normalize(p,t.vremya.to_pydatetime(),*[cents(x) for x in (t.open,t.high,t.low,t.close)],
                      t.volume,tick='.01',price_factor=1,forbidden=t.zapret_div)
            for p in PAPERS for t in market['bary'][p].itertuples()]
    by_date = {}
    for b in bars:
        by_date.setdefault(b.time.date(),[]).append(b)
    return index(bars),by_date


def daily(market, role, lag):
    tape,by_date = normalized(market)
    dates = sorted(d for d in by_date if d>=TRADE.date() and d.weekday()<5)
    decisions = {}
    for d in dates:
        if role=='author':
            results = signal(tape,d,lag)
        else:
            bars = sorted(by_date.get(prior(d),[])+by_date[d],key=lambda b:b.time,reverse=True)
            results = single(bars,d,lag)
        for (p,book),event in results.items():
            decisions.setdefault((p,book),{})[d] = event
    return tape, decisions


def nights(ref):
    tasks = {p:[] for p in PAPERS}
    for e in ref['events'].itertuples():
        if e.signal_date>=TRADE:
            require(e.signal_time==e.signal_date+pd.Timedelta(minutes=1070),'fixed evening')
            tasks[e.ticker].append(e.signal_date.date())
    return tasks


def evaluate(market, role, book, context, ref):
    tape, decisions = context
    is_author = role=='author'
    day = rights05.daytime if is_author else intervals05.request
    eve = rights05.evening if is_author else intervals05.request
    solver = rights05.play if is_author else intervals05.resolve
    horizon = max(max(s) for s in tape.values())+BAR
    positions,register,ledger = {},[],[]
    night_dates = nights(ref)
    for p in PAPERS:
        schedule = decisions.get((p,book.removeprefix('E_')),{})
        daily = {d:day(d,e) for d,e in schedule.items() if e.status=='ELIGIBLE'}
        orders = list(daily.values())
        if book.startswith('E_'):
            orders += [eve(d) for d in night_dates[p]]
        actions = solver(tape[p],orders,horizon)
        times = pd.DatetimeIndex(market['bary'][p].vremya)
        result = positions[p] = np.zeros(len(times))
        for d,e in sorted(schedule.items()):
            q = daily.get(d)
            reason = actions[q].reason if q else e.status
            register.append((p,d.isoformat(),e.probe,e.k,e.first_market,e.structural,
                             e.status,e.target,reason))
        for q,a in sorted(actions.items(),key=lambda z:z[0].known):
            ledger.append((p,q.night,q.known,q.target,q.expires,q.due,a.reason,a.entry,a.exit))
            if a.entry:
                require(a.exit and a.exit>a.entry,'unexpected terminal position')
                if is_author:
                    j,k = times.get_indexer([a.entry,a.exit])
                    require(0<=j<k and not result[j:k].any(),'unavailable or occupied')
                    result[j:k] = 1.
                else:
                    result += (times>=a.entry)&(times<a.exit)
        require(np.max(result)<=1.,'overlap')
    tables, scores = (author if is_author else independent)(market,positions)
    tables['cash'] = cash(tables['trades'])
    tables['decisions_day'] = pd.DataFrame(register,columns='ticker date t k m structural rule target result'.split())
    tables['requests'] = pd.DataFrame(ledger,columns='ticker night known target expires due result entry exit'.split())
    if book=='E_REF':
        for k in NIGHT:
            tables[k] = ref[k].copy()
        tables['ledger'][['old_x','x','delta_x','fee']] *= WEIGHT
    return tables,scores
