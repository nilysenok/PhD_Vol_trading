"""Count disagreements on the same free slots, before looking at returns."""
import pandas as pd
from events_s607 import NAMES,START,require,STEP
from screen01 import valid_key,PARTS

from coverage_s606 import orders,group

CENTERS=dict(A=("Q","AS","AU","AL","AP"),B=("Q","BH","BL"),C=("Q","CO","CH"))
D_CONTROLS=dict(A=("AS","AP"),B=("BH","BL"),C=("CO","CH"))
ACTIVE=tuple(prefix+c for prefix in ("","E_") for c in CENTERS)
MAIN=tuple((prefix+c,prefix+b) for prefix in ("","E_") for c,den in CENTERS.items() for b in den)
ADDED=tuple(("E_"+c,"REF") for c in CENTERS)
PAIRS=MAIN+ADDED
MATCHES=tuple((prefix+c,prefix+b) for prefix in ("","E_") for c,den in D_CONTROLS.items() for b in den)
EXTRA=tuple((pr+a,pr+"Q") for pr in ("","E_") for a in ("AS","AU","AL","AP","BH","BL","CO","CH"))


def rights(paths,role):
    base=paths["Q"]["opportunities"]
    valid_key(base)
    keys=pd.MultiIndex.from_frame(base[["ticker","den"]])
    fields={}
    for p,item in paths.items():
        data=orders(item,keys,p)
        free,clean=occupancy(item["trades"],base,role)
        fields["free_"+p]=free
        fields["clean_"+p]=clean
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


def occupancy(trades,f,role):
    # A previous purchase locks every later date through its sale, inclusive.
    if role=="author":
        busy=set()
        clean=set()
        for t in trades.itertuples():
            enter=t.vhod.normalize()
            last=t.vyhod.normalize() if pd.notna(t.vyhod) else f.den.max()
            busy.update((t.ticker,d) for d in pd.bdate_range(enter+pd.Timedelta(days=1),last))
            if t.vhod==enter+76*STEP and t.vyhod==enter+104*STEP:
                clean.add((t.ticker,enter))
        keys=pd.MultiIndex.from_frame(f[["ticker","den"]])
        return ~keys.isin(busy),keys.isin(clean)
    require(role=="independent","role")
    output=[]
    exits=dict()
    for r in trades.itertuples():
        key=(r.ticker,r.vhod.date())
        require(key not in exits,"repeated entry")
        exits[key]=(r.vhod,r.vyhod)
    for symbol,group in f.groupby("ticker",sort=False):
        current=None
        for d in group.den:
            k=(symbol,d.date())
            free=current is None or pd.notna(current) and current<d
            precise=False
            if k in exits:
                entry,current=exits.pop(k)
                require(free,"overlapping campaigns")
                precise=entry-d==pd.Timedelta(minutes=760) and current-d==pd.Timedelta(minutes=1040)
            output.append((free,precise))
    require(not exits,"entry outside calendar")
    return zip(*output)


def validate(f):
    valid_key(f)
    require(f.index.equals(pd.RangeIndex(len(f))) and
            f[["ticker","den"]].equals(f[["ticker","den"]].sort_values(["ticker","den"])),"grid order")
    for p in NAMES[1:]:
        right,x,y=f[p],f["select_"+p],f["fill_"+p]
        require(right.dtype==x.dtype==y.dtype==bool and not (y&~x|f["clean_"+p]&~y).any()
                and x.equals(right&f["free_"+p]),"inconsistent availability")
        if p.startswith("E_"):
            s,n=f["ask_night_"+p],f["night_"+p]
            require(not (x&s|n&~s|s&~f.REF).any(),"evening priority")
    for a,b in MAIN+EXTRA:
        require(not (f[a]&~f[b]).any(),"not nested")
        common=f["select_"+a]&f["select_"+b]
        require(not (common&(f["fill_"+a]^f["fill_"+b])).any(),"common fill")
    require(f.ask_night_REF.equals(f.REF&f.free_REF),"REF availability")


def masks(z,a,b):
    common=z["free_"+a]&z["free_"+b]
    if b=="REF":
        return {"added":common&z["fill_"+a]}
    p,q=z[a],z[b]
    x,y=z["fill_"+a],z["fill_"+b]
    right=common&q&~p
    return dict(both=common&p&q,right=right,bought_inside=common&p&q&x&y,bought_right=right&y)


def classify(r,a,b):
    if not (r["free_"+a] and r["free_"+b]):
        return
    if b=="REF":
        if r["fill_"+a]:
            yield "added"
        return
    if r[b] and not r[a]:
        yield "right"
        if r["fill_"+b]:
            yield "bought_right"
    elif r[a] and r[b]:
        yield "both"
        if r["fill_"+a] and r["fill_"+b]:
            yield "bought_inside"


def support(f,role):
    require(role in ("author","independent"),"role")
    output=[]
    for part,years in PARTS.items():
        z=f.loc[f.den.dt.year.isin(years)]
        records=z[z.Q].to_dict("records") if role=="independent" else []
        for a,b in PAIRS:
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
        for p in ACTIVE:
            t=z[z["clean_"+p]]
            output.append(group(p,"TIME",part,"prompt",t.den.nunique(),t.ticker.nunique(),len(t)))
    require(len(output)==194,"support inventory")
    return output
