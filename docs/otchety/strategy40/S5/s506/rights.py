"""Compile pre-committed rights, then resolve separately in each of the 25 books."""
import numpy as np
import pandas as pd

from conditional import intervals05, rights05
from conditional.schedule05 import address, BAR
from conditional.independent05 import start
from r05_adapter import PAPERS, require
from s506.schema import NAMES


def request(d,author):
    if author:
        target=address(d,14)
        return rights05.Request(False,address(d,12)+BAR,target,target,address(d,45))
    return intervals05.Request(False,start(d,13),start(d,14),start(d,14),start(d,45))


def clear(own,days,evening,horizon,author):
    daily=[request(d,author) for d in days]
    if author:
        orders=daily+[rights05.evening(d) for d in evening]
        actions=rights05.play(own,orders,horizon)
    else:
        orders=[intervals05.request(d) for d in evening]+daily
        actions=intervals05.resolve(own,orders,horizon)
    require(len(actions)==len(orders),'missing request')
    return sorted(actions.items(),key=lambda z:(z[0].known,not z[0].night))


def execute(market, role, name, schedule, nights, openings):
    require(role in ('author','independent') and name in NAMES[1:],'book ID')
    base=name.removeprefix('E_')
    author=role=='author'
    result,ledger={},[]
    horizon=max(max(row) for row in openings.values())+pd.Timedelta(minutes=10)
    for p in PAPERS:
        selected=schedule[base,p] if base!='REF' else ()
        evening=nights[p] if name.startswith('E_') else ()
        axis=pd.DatetimeIndex(market['bary'][p].vremya)
        starts,stops=[],[]
        for req,act in clear(openings[p],selected,evening,horizon,author):
            accepted=act.reason not in ('SPENT','RESERVED','OCCUPIED','NIGHT_LOCK')
            release=None
            if accepted:
                release=act.entry or req.expires
                if act.reason=='BAN':
                    release=axis[axis.searchsorted(req.target)]
                    require(openings[p][release].forbidden and release<=req.expires,'release')
            ledger.append((p,'NIGHT' if req.night else 'DAY',req.night,req.known,req.target,
                           req.expires,req.due,act.reason,act.entry,act.exit,accepted,release))
            if act.entry is not None:
                starts.append(act.entry)
                if act.exit is not None:
                    stops.append(act.exit)
        v=np.zeros(len(axis))
        if author:
            for stamps,change in ((starts,1.),(stops,-1.)):
                ii=axis.get_indexer(stamps)
                require(len(set(ii))==len(ii) and (ii>=0).all(),'off clock')
                v[ii]+=change
            result[p]=v.cumsum()
        else:
            require(len(stops)<=len(starts)<=len(stops)+1,'censoring')
            last=-1
            for i,j in zip(axis.searchsorted(starts),[*axis.searchsorted(stops),len(axis)]):
                require(last<i<j,'simultaneous release')
                v[i:j]=1.
                last=j
            result[p]=v
    fields='ticker kind night known target expires due result entry exit accepted release'.split()
    orders=pd.DataFrame(ledger,columns=fields)
    for field in ('night','accepted'):
        orders[field]=orders[field].astype(bool)
    for field in ('known','target','expires','due','entry','exit','release'):
        orders[field]=pd.to_datetime(orders[field])
    return result,orders
