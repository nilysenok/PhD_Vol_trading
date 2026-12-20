"""Chronological denominators. No threshold or direction is fitted from evaluation."""
from math import fsum
import numpy as np
import pandas as pd
from coverage_s607 import NAMES,MAIN,EXTRA,PARTS,require
from trace_s607 import LEGS,LEVEL_FIELDS,HIGHS
from components_s607 import components
from axes_s607 import changes
from night_s607 import threshold,breakdown
from cohorts_s607 import bridge
from finance_s607 import portfolios,attribution,deposits


def counts(f):
    return dict(n=len(f),dates=f.den.nunique(),papers=f.ticker.nunique())


def availability(f,parts):
    rows=[]
    for part,years in PARTS.items():
        z=f[f.den.dt.year.isin(years)]
        missing=~z.den.isin(parts)
        for cause,mask in {"no_market":missing,"holes":z.gaps.ne(0),"zero":z.zeros.ne(0),
                "flat":z.flat,"all":z.Q|~z.Q,"ready":z.state.eq("READY"),"Q":z.Q,
                "holes_zero":z.gaps.ne(0)&z.zeros.ne(0),"holes_flat":z.gaps.ne(0)&z.flat,
                "zero_flat":z.zeros.ne(0)&z.flat,"all_three":z.gaps.ne(0)&z.zeros.ne(0)&z.flat}.items():
            rows.append(dict(part=part,kind="overlap",reason=cause,**counts(z[mask])))
        for reason,g in z.groupby("cause"):
            rows.append(dict(part=part,kind="first",reason=reason or "ready",**counts(g)))
        for k in ("gaps","zeros"):
            for b in range(15):
                rows.append(dict(part=part,kind=k,reason=str(b),**counts(z[(z[k]&(1<<b))!=0])))
    return pd.DataFrame(rows)


def condition(z,p):
    x=p.removeprefix("E_")
    if x=="A":
        return [("upper",z.shrink_top.gt(0)),("inside",z.AP),("straddle",z.straddle2)]
    if x=="B":
        return [("same_high",z.BH),("raised_low",z.BL)]
    if x=="C":
        return [("mixed",z.mixed),("ordered",z.CO),("finish",z.run)]
    return [("rule",z[x])]


def high_counts(f,tape):
    d=f.merge(tape[["source_id",*HIGHS]],on="source_id",validate="one_to_one")
    rows=[]
    for part,years in PARTS.items():
        z=d.loc[d.den.dt.year.isin(years)]
        ready=z.state.eq("READY")
        for stage,mask in [("available",z.H1.notna()&z.H2.notna()),("ready",ready),
                           *[(k,z[k]) for k in ("Q","BH","BL","B")]]:
            g=z[mask]
            for group,v in (("all",g),*list(g.groupby("ticker"))):
                rows.append(dict(part=part,stage=stage,ticker=group,**counts(v),
                    distinct_H1=v.H1.nunique(),distinct_H2=v.H2.nunique(),equal=int((v.H1==v.H2).sum()),
                    flat1=int(v.high1_flat.gt(0).sum()),flat2=int(v.high2_flat.gt(0).sum()),
                    flat_both=int((v.H1.eq(v.H2)&v.high1_flat.gt(0)&v.high2_flat.gt(0)).sum()),
                    repeat1=int(v.H1_count.gt(1).sum()),repeat2=int(v.H2_count.gt(1).sum()),
                    only_flat=int((v.H1.eq(v.H2)&v.high1_only_flat.eq(1)&v.high2_only_flat.eq(1)).sum())))
    return pd.DataFrame(rows)


def classifications(z,index):
    flags={"above_H1":z.close_break.gt(0),"not_above_H1":z.close_break.le(0),
           "entry_missing":~z.source_id.isin(index.index[index.available]),
           "no15":~z.source_id.isin(index.index[index.slot15]),
           "entry_le_H2":z.source_id.isin(index.index[index.below_H2.eq(1)]),
           "entry_le_W":z.source_id.isin(index.index[index.below_W.eq(1)]),
           "both_straddle":z.straddle1&z.straddle2,"inside":z.AP,
           "second_touch":z.signs.str[4:].str.contains("0"),
           "first_touch":z.signs.str[:4].str.contains("0"),"flat_close2":z.M2.eq(z.m2),
           "H1_flat":z.H1.eq(z.L1),"H1_le_L2":z.H1.le(z.L2),
           "shift9":z.signs.str[3]!=z.signs.str[4],"cross9":z.signs.str[3].eq("+")&z.signs.str[4].eq("-"),
           "tie11_12":z.signs.str[5:7].str.contains("0"),"ABC":z.A&z.B&z.C}
    for key,vals in (("orient",range(3)),("p2",range(5)),("roof",range(-1,2)),("floor",range(-1,2))):
        flags.update({key+"_"+str(v):z[key].eq(v) for v in vals})
    return flags


def study(f,tape,flow,fills):
    steps=[]
    move=[]
    split=[]
    index=tape.set_index("source_id")
    for part,years in PARTS.items():
        z=f.loc[f.den.dt.year.isin(years)]
        flags=classifications(z,index)
        places=z[["ticker","den"]]
        for p in NAMES[1:]:
            actual=flow[(flow.path==p)&(flow.session=="DAY")&flow.den.dt.year.isin(years)]
            require(actual.source_id.tolist()==z.source_id.tolist(),"order calendar")
            funnel=[("all",z.Q|~z.Q),("own",z.gaps.eq(0)),("ready",z.state.eq("READY")),("Q",z.Q),*condition(z,p),("right",z[p]),
                    ("free",z["free_"+p]),("submitted",z["select_"+p]),("buy",z["fill_"+p]),
                    ("sold",actual.exit.notna().to_numpy()),("prompt",z["clean_"+p])]
            mask=z.Q|~z.Q
            last=total=counts(z)
            for tag,flag in funnel:
                mask=mask&flag
                if tag in ("right","submitted","buy","prompt"):
                    require(mask.equals(z[dict(right="",submitted="select_",buy="fill_",prompt="clean_")[tag]+p]),
                            "attrition order "+p+" "+tag)
                vals=counts(z[mask])
                rec=dict(path=p,part=part,stage=tag,**vals)
                for k,v in vals.items():
                    rec["share_"+k]=v/last[k] if last[k] else None
                    rec["base_"+k]=v/total[k] if total[k] else None
                steps.append(rec)
                last=vals
            bought=fills[(fills.path==p)&(fills.session=="DAY")&(fills.part==part)].set_index("source_id")
            trace=index.loc[bought.index]
            require(trace.available.all() and len(trace)==int(z["fill_"+p].sum()) and
                    (trace.price.to_numpy()==bought.price.to_numpy()).all(),"observed entry")
            require((abs(trace.entry_gap-bought.gap)<=2.e-12).all() and
                    (abs(trace.entry_gap+trace.waiting.fillna(0.)-bought.wait)<=2.e-12).all(),"price delay")
            for tag in [*LEGS,*LEVEL_FIELDS]:
                sample=trace[tag].dropna()
                positive=(trace[tag+"_side"]>0).sum() if tag.endswith("_W") else (sample>0).sum()
                move.append(dict(path=p,part=part,leg=tag,n=len(sample),positive=int(positive),
                                 sum=fsum(sample) if len(sample) else None))
            for name,flag in flags.items():
                if name in ("entry_le_H2","entry_le_W"):
                    flag=flag&z["fill_"+p]
                for step,test in (("right",z[p]),("submitted",z["select_"+p]),("buy",z["fill_"+p])):
                    split.append(dict(path=p,part=part,category=name,stage=step,**counts(places[flag&test])))
    return dict(highs=high_counts(f,tape),funnel=pd.DataFrame(steps),price=pd.DataFrame(move),events=pd.DataFrame(split))


def compare_flags(f,fills):
    rows=[]
    day=fills[fills.session=="DAY"]
    amounts={(p,r):g.set_index("source_id").net for (p,r),g in day.groupby(["path","part"])}
    for part,years in PARTS.items():
        z=f[f.den.dt.year.isin(years)&f.Q]
        for a,b in MAIN+EXTRA+tuple(("E_"+q,q) for q in NAMES[1:13]):
            s=pd.DataFrame({key+"_"+k:z[key+p] for key in ("","free_","fill_") for k,p in zip("ab",(a,b))})
            s.columns=["a","b","free_a","free_b","fill_a","fill_b"]
            for side,p in zip("ab",(a,b)):
                v=amounts.get((p,part),pd.Series(dtype=float))
                s["net_"+side]=z.source_id.map(v)
                require(s["net_"+side].notna().equals(s["fill_"+side]),"fill mapping")
            for key,sub in s.groupby(list(s)[:6]):
                rows.append(dict(left=a,right=b,part=part,**dict(zip(list(s)[:6],key)),
                                 **counts(z.loc[sub.index]),net_left=fsum(sub.net_a.dropna())/17,
                                 net_right=fsum(sub.net_b.dropna())/17))
    return pd.DataFrame(rows,columns="left right part a b free_a free_b fill_a fill_b n dates papers net_left net_right".split())


def displaced(f,flow,fills):
    rows=[]
    ref=fills[fills.path=="REF"].set_index("source_id").net
    for p in NAMES[13:]:
        z=f[f.REF].copy()
        other=fills[(fills.path==p)&(fills.session=="NIGHT")].set_index("source_id").net
        day=flow[(flow.path==p)&(flow.session=="DAY")].set_index("source_id")
        z["ref_net"]=z.source_id.map(ref)
        z["net"]=z.source_id.map(other)
        x,y=z.ref_net.notna(),z.net.notna()
        require(x.equals(z.night_REF) and y.equals(z["night_"+p]),"night fills")
        free=z.free_REF&z["free_"+p]
        direct=x&free&z["select_"+p]
        require(not (direct&y).any() and not (x&free&~y&~direct).any(),"unattributed night")
        closed=z.source_id.map(day.exit)
        early=closed.lt(z.den+pd.Timedelta(minutes=1070))
        z["part"]=np.where(z.den.dt.year<2019,"R1","R2")
        z["case"]=np.select([x&y,direct&~z["fill_"+p],direct&early,direct,x,y,
                              z.ask_night_REF&~z["ask_night_"+p]],
                             ["common","failed_day","sold_day","held_day","chain_loss","chain_gain",
                              "order_only"],default="no_trade")
        z["status"]=z.source_id.map(day.own)
        require((abs(z.loc[x&y,"net"]-z.loc[x&y,"ref_net"])<2.e-12).all(),"same night")
        for (part,kind,status),g in z.groupby(["part","case","status"]):
            rows.append(dict(path=p,part=part,case=kind,status=status,**counts(g),
                             ask=int(g["ask_night_"+p].sum()),asked_ref=int(g.ask_night_REF.sum()),
                             net=fsum(g.net.dropna())/17,ref=fsum(g.ref_net.dropna())/17))
    return pd.DataFrame(rows,columns="path part case status n dates papers ask asked_ref net ref".split())


def describe(rights,prefix,primary,review,family,total):
    fills,active=portfolios(primary)
    flow=primary["F"]
    trace=primary["I"]
    financial=set(pd.to_datetime(primary["D"].d.unique()))
    omitted,masks=changes(family,total)
    reserve=deposits(flow,fills)
    return dict(**bridge(fills,active,review["ranks"],flow,rights),
                **breakdown(flow,rights,fills,active,reserve),threshold=threshold(fills,active),
                **components(rights,trace,active,review["ranks"],family),
                **attribution(fills,active,family),**study(rights,trace,flow,fills),
                calendar=availability(rights,financial),reservation=reserve,
                morning=compare_flags(rights,fills),replacement=displaced(rights,flow,fills),
                tests=confirmations(family),sensitivity=primary["W"],omissions=omitted,masks=masks)


def confirmations(family):
    checks=[]
    for center,criteria in family["decision"].items():
        for key,v in criteria["money"].items():
            checks.append(dict(center=center,key=key,passed=v,stage=criteria["stage"],
                               missing=len(criteria["insufficient"]),unstable=len(criteria["unstable"])))
    require(len(checks)==202,"all tests")
    return pd.DataFrame(checks)
