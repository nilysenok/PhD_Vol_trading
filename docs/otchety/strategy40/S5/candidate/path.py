"""Single-ticker slots across gaps with fixed notional. Full-market financing is separate."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from capital05_money import author, independent
from conditional import intervals05, rights05
from peer05_engine import BOOKS
from r05_adapter import PAPERS, TRADE, require


@dataclass(frozen=True)
class Opening:
    forbidden: bool


def clock(market):
    yes,no = Opening(True),Opening(False)
    own = {}
    for p in PAPERS:
        b = market['bary'][p]
        own[p] = dict(zip(pd.DatetimeIndex(b.vremya).to_pydatetime(),
                          (yes if flag else no for flag in b.zapret_div)))
        require(len(own[p])==len(b),'opening axis')
    return own


def evening(events):
    dates = {p:[] for p in PAPERS}
    require(not events.duplicated(['ticker','signal_date']).any(),'duplicated evening')
    for row in events.itertuples():
        if row.signal_date>=TRADE:
            require(row.signal_time==row.signal_date+pd.Timedelta(minutes=1070) and
                    row.signal_start+pd.Timedelta(minutes=10)==row.signal_time,'night timing')
            dates[row.ticker].append(row.signal_date.date())
    return dates


def positions(market, role, book, daily, dates, openings):
    require(book in BOOKS and role in ('author','independent'),'book')
    a = role=='author'
    day = rights05.daytime if a else intervals05.request
    eve = rights05.evening if a else intervals05.request
    clear = rights05.play if a else intervals05.resolve
    horizon = max(max(s) for s in openings.values())+pd.Timedelta(minutes=10)
    path, rows = {},[]
    for p in PAPERS:
        signals = daily.get((p,book.removeprefix('E_')),{})
        orders = [day(d,e) for d,e in signals.items()]
        if book.startswith('E_'):
            orders += [eve(d) for d in dates[p]]
        actions = clear(openings[p],orders,horizon)
        times = pd.DatetimeIndex(market['bary'][p].vremya)
        starts,ends = [],[]
        for q,x in sorted(actions.items(),key=lambda z:z[0].known):
            rows.append((p,q.night,q.known,q.target,q.expires,q.due,x.reason,x.entry,x.exit))
            if x.entry is not None:
                starts.append(x.entry)
                if x.exit is not None:
                    ends.append(x.exit)
        if a:
            stamps = np.zeros(len(times)+1)
            for before,after in [(starts,1.),(ends,-1.)]:
                ix = times.get_indexer(before)
                require(len(set(ix))==len(ix) and (ix>=0).all(),'trade times')
                stamps[ix] += after
            active = stamps.cumsum()[:-1]
        else:
            active = np.zeros(len(times))
            ix = list(times.searchsorted(starts)) if starts else []
            end = list(times.searchsorted(ends)) if ends else []
            require(len(end)<=len(ix)<=len(end)+1,'open position')
            last = -1
            for j,k in zip(ix,end+[len(times)]):
                require(last<j<k,'overlap')
                last = k
                active[j:k] = 1.
        require(np.isin(active,[0.,1.]).all() and
                np.count_nonzero(np.diff(active,prepend=0.))==len(starts)+len(ends),'positions')
        path[p] = active
    ledger = pd.DataFrame(rows,columns='ticker night known target expires due result entry exit'.split())
    return path,ledger


def evaluate(market,role,book,daily,dates,openings):
    binary,log = positions(market,role,book,daily,dates,openings)
    tables,stats = (author if role=='author' else independent)(market,binary)
    actual = tables['trades']
    wanted = log.loc[log.entry.notna()]
    require(len(wanted)==len(actual),'fill count')
    def key(t,e,x):
        return t,e,None if pd.isna(x) else x
    require({key(t.ticker,t.entry,t.exit) for t in wanted.itertuples()}==
            {key(t.ticker,t.vhod,t.vyhod) for t in actual.itertuples()},'cash clocks')
    tables['requests'] = log
    return tables,stats
