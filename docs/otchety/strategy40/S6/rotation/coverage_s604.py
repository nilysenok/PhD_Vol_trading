"""Reconcile signal rights and actual occupancy before counting support."""
import pandas as pd
from events_s604 import NAMES,START,require
from screen01 import valid_key,PARTS

CENTERS=dict(A=("HA","LO"),B=("HB","HI"),C=("HC","BOX"))
STANDALONE=tuple(CENTERS)
ACTIVE=(*STANDALONE,*(f"E_{p}" for p in STANDALONE))
NESTED=tuple(pair for x,(h,s) in CENTERS.items() for pair in (
        (h,s),(h,"Q"),(x,"Q"),("E_"+h,"E_Q"),("E_"+x,"E_Q")))
EXITS=tuple((prefix+x,prefix+h) for x,(h,s) in CENTERS.items() for prefix in ("","E_"))
ADDED=tuple(("E_"+x,"REF") for x in CENTERS)
WEIGHT=("HB","ZB")
PAIRS=NESTED+EXITS+ADDED+(WEIGHT,)


def orders(item,keys,p):
    events=item["events"]
    decisions=item["decisions"]
    orders=item["orders"]
    e=events[pd.to_datetime(events.signal_date)>=START]
    d=decisions[pd.to_datetime(decisions.decision_time)>=START]
    require(e.source_id.is_unique and d.source_id.is_unique and orders.source_id.is_unique and
            set(e.source_id)==set(d.source_id) and set(orders.source_id)==set(d.loc[d.selected,"source_id"]),
            "decision and order inventory")
    require(orders.status.isin(["filled","div","expired","pending"]).all(),"status")
    bought=set(orders.loc[orders.status=="filled","source_id"])
    require(len(bought)==len(item["trades"]),"trade count")
    result={}
    for session in ("DAY","NIGHT"):
        if p=="REF":
            if session=="DAY":
                continue
            t=e
        else:
            t=e[e.session==session]
        key=t.set_index(["ticker","signal_date"]).source_id
        require(key.index.is_unique and key.index.isin(keys).all(),"outside opportunities")
        code=key.reindex(keys).reset_index(drop=True)
        result[session]=code,code.isin(orders.source_id),code.isin(bought)
    require(sum(int(row[2].sum()) for row in result.values())==len(bought),"unassigned fills")
    return result


def rights(paths):
    base=paths["Q"]["opportunities"]
    valid_key(base)
    keys=pd.MultiIndex.from_frame(base[["ticker","den"]])
    fields={}
    for p,item in paths.items():
        data=orders(item,keys,p)
        if p!="REF":
            require(base.equals(item["opportunities"]) and item["prefix"].equals(paths["Q"]["prefix"]),"source")
            code,selected,filled=data["DAY"]
            flag=base[p.removeprefix("E_")]
            require(code.notna().equals(flag) and code[flag].equals(base.loc[flag,"source_id"]),"right")
            if p.startswith("E_"):
                fields[p]=flag
            fields["select_"+p],fields["fill_"+p]=selected,filled
        if p=="REF" or p.startswith("E_"):
            code,selected,filled=data["NIGHT"]
            if p=="REF":
                fields["REF"]=code.notna()
                fields["ref_id"]=code.fillna("")
            else:
                require(code.fillna("").equals(fields["ref_id"]),"C118 evening")
            fields["ask_night_"+p]=selected
            fields["night_"+p]=filled
        else:
            require(not data["NIGHT"][0].notna().any(),"day path with evening order")
    f=pd.concat([base,pd.DataFrame(fields)],axis=1)
    validate(f)
    return f


def validate(f):
    valid_key(f)
    for p in NAMES[1:]:
        right,x,y=f[p],f["select_"+p],f["fill_"+p]
        require(right.dtype==x.dtype==y.dtype==bool and not (y&~x|x&~right).any(),"unearned buy")
        if p.startswith("E_"):
            s,n=f["ask_night_"+p],f["night_"+p]
            require(not (x&s|n&~s|s&~f.REF).any(),"evening priority")
    for a,b in NESTED:
        require(not (f[a]&~f[b]).any(),"not nested")
    for a,b in EXITS:
        require(f[a].equals(f[b]),"exit changed right")


def masks(z,a,b):
    if (a,b) in ADDED:
        return {"right_day":z[a],"bought_day":z["fill_"+a]}
    p,q=z[a],z[b]
    x,y=z["fill_"+a],z["fill_"+b]
    if (a,b)==WEIGHT:
        left=z.both_internal&p&~q
        right=z.both_internal&~p&q
        return dict(left=left,right=right,bought_left=left&x,bought_right=right&y)
    return dict(both=p&q,right=q&~p,bought_inside=p&q&x,bought_right=q&~p&y)


def classify(item,a,b):
    if (a,b) in ADDED:
        if item[a]:
            yield "right_day"
            if item["fill_"+a]:
                yield "bought_day"
        return
    if (a,b)==WEIGHT:
        if item["both_internal"] and item[a]!=item[b]:
            side="left" if item[a] else "right"
            yield side
            if item["fill_"+(a if item[a] else b)]:
                yield "bought_"+side
        return
    if item[a]:
        yield "both"
        if item["fill_"+a]:
            yield "bought_inside"
    elif item[b]:
        yield "right"
        if item["fill_"+b]:
            yield "bought_right"


def group(a,b,part,name,days,tickers,n):
    enough=days>=20 and tickers>=5
    return dict(center=a,control=b,part=part,group=name,keys=n,dates=days,tickers=tickers,
                status="PASS" if enough else "INSUFFICIENT")


def support(f,role):
    require(role in ("author","independent"),"role")
    output=[]
    for part,years in PARTS.items():
        z=f.loc[f.den.dt.year.isin(years)]
        records=z.to_dict("records") if role=="independent" else []
        for a,b in NESTED+ADDED+(WEIGHT,):
            if role=="author":
                for k,mask in masks(z,a,b).items():
                    t=z[mask]
                    output.append(group(a,b,part,k,t.den.nunique(),t.ticker.nunique(),len(t)))
            else:
                sets={k:set() for k in masks(z.iloc[:0],a,b)}
                for r in records:
                    for k in classify(r,a,b):
                        sets[k].add((r["den"],r["ticker"]))
                for k,g in sets.items():
                    output.append(group(a,b,part,k,len({d for d,_ in g}),len({s for _,s in g}),len(g)))
    require(len(output)==140,"support inventory")
    return output
