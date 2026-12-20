"""Role-local S5-03 orders, computed separately for each book and its actual evening slots."""
import numpy as np
import pandas as pd

from conditional import intervals05, rights05
from r05_adapter import PAPERS, require
from s503.schema import NAMES, SLOTS
from conditional.schedule05 import address, BAR
from conditional.independent05 import start


def daytime(d,q):
    require(q.status=='ELIGIBLE' and q.k==q.probe and q.k in SLOTS and q.target-q.k in (2,3),'order')
    target=address(d,q.target)
    return rights05.Request(False,address(d,q.k)+BAR,target,target,address(d,q.k+5))


def interval(d,q):
    if (q.status!='ELIGIBLE' or q.k!=q.probe or q.k not in (10,20,30,40)
            or q.target not in (q.k+2,q.k+3)):
        raise ValueError('bad offer')
    buy=start(d,q.target)
    return intervals05.Request(False,start(d,q.k+1),buy,buy,start(d,q.k+5))


def execute(market, role, name, signals, nights, openings):
    require(role in ('author','independent') and name in NAMES[1:], 'book ID')
    base = name.removeprefix('E_')
    author = role=='author'
    result, ledger = {}, []
    horizon = max(max(row) for row in openings.values())+pd.Timedelta(minutes=10)
    for p in PAPERS:
        selected = ((d,result.decisions[base]) for (d,key),result in signals.items()
                    if key==p and base!='REF')
        day = [(d,q) for d,q in selected if q.status=='ELIGIBLE']
        evening = nights[p] if name.startswith('E_') else ()
        if author:
            orders = [daytime(d,q) for d,q in day]+[rights05.evening(d) for d in evening]
            actions = rights05.play(openings[p],orders,horizon)
        else:
            orders = [intervals05.request(d) for d in evening]+[interval(d,q) for d,q in day]
            actions = intervals05.resolve(openings[p],orders,horizon)
        require(len(actions)==len(orders),'missing request')
        axis = pd.DatetimeIndex(market['bary'][p].vremya)
        starts,stops=[],[]
        for req,act in sorted(actions.items(),key=lambda z:(z[0].known,not z[0].night)):
            ledger.append((p,req.night,req.known,req.target,req.expires,req.due,
                           act.reason,act.entry,act.exit))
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
    fields='ticker night known target expires due result entry exit'.split()
    return result,pd.DataFrame(ledger,columns=fields)
