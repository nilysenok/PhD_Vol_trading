"""Ledger of first, second and independent evening decisions. A key is unique per leg."""
from dataclasses import astuple, fields
import numpy as np
import pandas as pd
from r05_adapter import PAPERS,require
from s505.events import play
from s505.intervals import resolve
from s505.schema import NAMES, Intent, Outcome


FIELDS=['ticker','night']+[f.name for c in (Intent,Outcome) for f in fields(c)]
TIMES=['known','target','expires','due','confirm','entry','exit','release']


def execute(market,role,name,signals,nights,openings,lag=2):
    require(role in ('author','independent') and name in NAMES[1:] and lag in (2,3),'book')
    base=name.removeprefix('E_')
    author=role=='author'
    result,ledger={},[]
    grouped={p:{} for p in PAPERS}
    if base!='REF':
        for (d,p),s in signals.items():
            if s.f.t:
                grouped[p][d]=s
    for p in PAPERS:
        late=nights[p] if name.startswith('E_') else ()
        actions=(play if author else resolve)(openings[p],grouped[p],late,base,lag)
        require(len(actions)==len(late)+2*len(grouped[p]),'incomplete request universe')
        axis=pd.DatetimeIndex(market['bary'][p].vremya)
        starts,stops=[],[]
        for req,act in sorted(actions.items(),key=lambda z:z[0].known):
            ledger.append((p,req.kind=='NIGHT',*astuple(req),*astuple(act)))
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
    requests=pd.DataFrame(ledger,columns=FIELDS).astype(
        {**{k:'datetime64[ns]' for k in TIMES},'night':'bool','accepted':'bool'})
    require(not requests.duplicated(['ticker','known']).any() and
            requests.release.notna().equals(requests.accepted) and
            (requests.loc[requests.entry.notna(),'release']==requests.loc[
                requests.entry.notna(),'entry']).all(),'clock or reserve')
    return result,requests
