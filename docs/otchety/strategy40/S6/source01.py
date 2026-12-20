"""In-memory S6-01 callbacks. No history loader, data paths, or CLI."""
from fractions import Fraction
import importlib
import sys
import numpy as np
import pandas as pd

import author01
import peer01
from units01 import verify_sources, prefix_units, require
from screen01 import NAMES,YEARS,SYMBOLS

KRUGI = verify_sources()
sys.path[:0] = [str(KRUGI),str(KRUGI.parents[3]/"scripts/diap")]
from c110_saved_source import NATIVE
from c116_orders import execution,LEDGER,ORDERS,DECISIONS
from c116_independent_execution import simulate
from c118_sides import evaluate

ARM = ("CTRL",*NAMES)
IDS = tuple("S6-01:"+p for p in ARM)
PREFIX = tuple(pd.Timedelta(minutes=i) for i in (1070,1080,1090))
STEP = pd.Timedelta(minutes=10)
REF = "C118:S6-1"
FEATURES = ["ticker","den","source_id","reference_bar","point","L","D","C0","state","at","bar",
            "weight_sum","simple_sum","distance","floor"]+list(NAMES[1:])
EVIDENCE = ["ticker","den","slot","bar","vremya","open","high","low","close","volume"]
COMMON = ["ticker","den","A20","Q0","A20_defined","Q0_defined"]


def details(ticker,day,series,slots,level,d,eligible):
    """Report-only fields. No decision uses these numerical approximations."""
    rows=[]
    for j in range(3):
        at = day+PREFIX[j]
        if j in slots:
            loc = slots[j]
            rows.append((ticker,day,j,loc,at,*(float(series[k].iat[loc])
                        for k in ("open","high","low","close","volume"))))
        else:
            rows.append((ticker,day,j,-1,at,*([np.nan]*5)))
    if not eligible or len(slots)!=3 or any(r[-1]==0 for r in rows):
        return rows,("", "",np.nan,np.nan)
    prefix_units(ticker,[r[4] for r in rows])
    z = [Fraction(r[-2])-Fraction(level) for r in rows]
    weighted = sum(Fraction(r[-1])*x for r,x in zip(rows,z))
    floor = min(r[-3] for r in rows)
    return rows,(str(weighted),str(sum(z)),float(z[-1]/Fraction(d)),float((Fraction(floor)-Fraction(level))/Fraction(d)))


def author(ctx,events,stream):
    """Last upper point on each day. Array search and fraction predicate."""
    raw=ctx["bars"]
    ticker=ctx["ticker"]
    index=pd.DatetimeIndex(raw.vremya)
    native=ctx["standard"].set_index("bar")
    upward={}
    for point in stream.itertuples():
        if point.qualified and point.direction==1:
            upward[index[point.bar].normalize()] = point
    for event in events.itertuples():
        day=event.signal_date
        point=upward[day]
        level=float(point.level)
        depth=float(native.at[point.bar,"A14"])
        closing=float(raw.close.iat[event.bar])
        bars,slots=[],{}
        if closing>level:
            for j,offset in enumerate(PREFIX):
                at=day+offset
                i=int(index.searchsorted(at))
                if i<len(raw) and index[i]==at:
                    slots[j]=i
                    bars.append(author01.Bar(1070+10*j,*(float(raw[k].iat[i])
                                for k in ("open","low","high","close","volume"))))
        result=author01.filters(bars,level,depth,closing)
        inside=result.state!="OUTSIDE_ANCHOR"
        flags=result.permits if inside else frozenset(NAMES[1:])
        stamp=day+pd.Timedelta(minutes=1100) if inside else event.signal_time
        ref=slots.get(2,-1) if inside else event.bar
        yield event,point.bar,level,depth,closing,result.state,stamp,ref,flags,slots


def independent(ctx,events,stream):
    """Independent point collection and exact time lookup."""
    raw=ctx["bars"]
    dates=raw.vremya.dt.normalize()
    standard=ctx["standard"]
    history={}
    for row in stream.loc[stream.qualified.astype(bool)&(stream.direction==1)].itertuples():
        history.setdefault(dates.iat[row.bar],[]).append((int(row.bar),float(row.level)))
    lookup=pd.Series(np.arange(len(raw)),index=pd.DatetimeIndex(raw.vremya))
    atr=dict(zip(standard.bar,standard.A14))
    for event in events.itertuples():
        key=event.signal_date
        current=key.date()
        pos,upper=max(history[key])
        prev=float(raw.close.iloc[event.bar])
        d=float(atr[pos])
        signal=peer01.Signal(event.signal_time,Fraction(1),upper,event.L_star,prev,d)
        if prev<=upper:
            yield event,pos,upper,d,prev,"OUTSIDE_ANCHOR",event.signal_time,event.bar,frozenset(peer01.BRANCHES),{}
            continue
        tape=[]
        mapping={}
        for slot,minute in enumerate(peer01.SLOTS):
            at=peer01.stamp(current,minute)
            if at in lookup:
                number=int(lookup.at[at])
                mapping[slot]=number
                src=raw.iloc[number]
                tape.append(peer01.Bar(at,float(src.low),float(src.high),float(src.close),
                                       float(src.volume),float(src.open)))
        outcome,flags=peer01.filters(signal,tape,current)
        when=pd.Timestamp(peer01.stamp(current,1100))
        yield event,pos,upper,d,prev,outcome,when,mapping.get(2,-1),flags,mapping


def generate(role,cache,full,lib):
    if role=="author":
        require(cache.bind(full) is None,"damaged source")
        origin=evaluate(cache.contexts,REF,0,None)
        native=lib.context_tables(cache,{t:dict(aux=dict(native_state=c["standard"])) for t,c in cache.contexts.items()})
    else:
        origin=cache.source(full,REF,0)
        require(cache.error is None,"damaged independent source")
        native=lib.context_tables(cache)
    rows,proof=[],[]
    for ticker in SYMBOLS:
        ctx=cache.contexts[ticker]
        events=origin["events"].loc[origin["events"].ticker==ticker]
        stream=origin["crossings"].loc[origin["crossings"].ticker==ticker]
        walk=author if role=="author" else independent
        for e,point,l,d,c0,s,at,bar,flags,slots in walk(ctx,events,stream):
            trace,components=details(ticker,e.signal_date,ctx["bars"],slots,l,d,s!="OUTSIDE_ANCHOR")
            proof.extend(trace)
            rows.append((ticker,e.signal_date,e.source_id,e.bar,point,l,d,c0,s,at,bar,*components,
                         *(p in flags for p in NAMES[1:])))
    native["source_native"]=native["source_native"][["ticker",*NATIVE]].copy()
    native["source_common"]=native["source_common"][COMMON].copy()
    features=pd.DataFrame(rows,columns=FEATURES).astype({p:bool for p in NAMES[1:]})
    raw=pd.DataFrame(proof,columns=EVIDENCE)
    return dict(**origin,**native,opportunities=features,prefix=raw)


def route(base,p):
    flags=base["opportunities"]
    enabled=flags.loc[flags[p]].set_index("source_id")
    events=base["events"].loc[base["events"].source_id.isin(enabled.index)].copy()
    if not events.empty:
        events["signal_time"]=events.source_id.map(enabled["at"])
        events["bar"]=events.source_id.map(enabled["bar"]).astype(int)
        events["signal_start"]=events.signal_time-STEP
        events["L_star"]=events.source_id.map(enabled["L"])
        require((events.bar>=0).all() and len(events)==len(enabled),"incomplete selected trace")
    return events.reset_index(drop=True)


def execute(role,contexts,events):
    positions={}
    outputs={k:[] for k in ("decisions","ledger","orders")}
    for ticker in SYMBOLS:
        ctx=contexts[ticker]
        raw=ctx["bars"]
        end=raw.vremya.iat[-1]+STEP
        part=events[events.ticker==ticker]
        if role=="author":
            save=dict(events=part)
            pos=execution({ticker:ctx},"S6",save,end)
            positions[ticker]=pos[ticker]
        else:
            positions[ticker],decisions,ledger,orders=simulate(raw,part,ticker,end)
            save=dict(decisions=decisions,ledger=ledger,orders=orders)
        for k in outputs:
            if len(save[k]):
                outputs[k].append(save[k])
    tables={key:pd.concat(parts,ignore_index=True) if parts else pd.DataFrame(columns=columns)
            for (key,parts),columns in zip(outputs.items(),(DECISIONS,LEDGER,ORDERS))}
    tables["decisions"]["selected"]=tables["decisions"].selected.astype(bool)
    return positions,tables


class Callbacks:
    def __init__(self,role,views,descriptors):
        require(role in ("author","independent") and set(descriptors)=={"S5","S6"},"callback role")
        self.lib=importlib.import_module("c118_"+("independent_" if role=="independent" else "")+"pipeline")
        self.role=role
        self.cache=self.lib.SourceCache()
        self.market,self.standard,self.original=views[:3]
        self.ctrl=descriptors["S6"]
        self.features=None
        self.used=[]

    def call(self,p):
        require(len(self.used)<9 and ARM[len(self.used)]==p,"callback order")
        self.used.append(p)
        lib=self.lib
        m=self.market
        if p=="CTRL":
            return lib.control_result(m,self.standard,self.original,self.ctrl)
        if p=="REF":
            return lib.central_result(m,REF,cache=self.cache,years=YEARS,offset=0)
        if self.features is None:
            self.features=generate(self.role,self.cache,m,lib)
        tables={k:v for k,v in self.features.items() if k!="events"}
        try:
            events=tables["events"]=route(self.features,p)
            positions,evidence=execute(self.role,self.cache.contexts,events)
            tables.update(evidence)
            tables={**lib.assemble(m,positions),**tables}
            tables["source_calendar"]=pd.DataFrame(dict(date=m["dni"]))
            view=dict(tables=tables,market=m,metadata=dict(policy_id="S6-01:"+p,offset=0,policy_years=list(YEARS),
                input_arrays=lib.input_proof(m),input_bar_inventory=lib.input_inventory(m),
                source_digest=lib.digest({t:b[list(lib.SOURCE_FIELDS)] for t,b in sorted(m["bary"].items())}),
                feature_version="S6-01:v2"))
            lib.rate_evidence(view)
            return dict(views={"primary":view})
        except BaseException as e:
            e.s601_partial=tables
            raise
