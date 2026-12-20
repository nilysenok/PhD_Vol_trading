"""Denominators, price legs, occupancy, substitutions and all predeclared decisions."""
from math import fsum
import numpy as np
import pandas as pd
from coverage_s606 import NAMES,ACTIVE,MAIN,EXTRA,PARTS,require
from trace_s606 import LEGS,RETRACE,LEVELS
from components_s606 import components,LEVEL_FIELDS
from axes_s606 import changes
from finance_s606 import portfolios,attribution,deposits


def counts(f):
    return dict(n=len(f),dates=f.den.nunique(),papers=f.ticker.nunique())


def availability(f,parts):
    rows=[]
    for part,years in PARTS.items():
        z=f[f.den.dt.year.isin(years)]
        missing=~z.den.isin(parts)
        for cause,mask in {"no_market":missing,"different_prior":z.prior.ne(z.own),
                "six_missing":z.previous_slots.lt(6),"zero":z.zeros.ne(0),"zone_flat":z.L.eq(z.U),
                "range_flat":z.H.eq(z.F),"pre_session":z.prebar.ge(0),
                "prior_not_full":z.prior_incomplete,"extra_close":z.after_old,
                "weekend_prior":z.own.dt.weekday.ge(5),"current_hole":z.gaps.ge(64),
                "all":z.Q|~z.Q,"ready":z.Q}.items():
            rows.append(dict(part=part,kind="overlap",reason=cause,**counts(z[mask])))
        for reason,g in z.groupby("cause"):
            rows.append(dict(part=part,kind="first",reason=reason or "ready",**counts(g)))
        for k,m in (("gaps",15),("zeros",16)):
            for b in range(m):
                rows.append(dict(part=part,kind=k,reason=str(b),**counts(z[(z[k]&(1<<b))!=0])))
    return pd.DataFrame(rows)


def condition(z,p):
    x=p[-1]
    if x=="A":
        return [("accepted",z.accepted.ge(0)),("fell",z.C2.lt(z.L)),("inside",z.Z)]
    if x=="B":
        return [("touch",z.touch.ge(0)),("high",z.break_high.ge(0)),("close",z["T"]),("final",z.BZ),("first",z.B)]
    if x=="C":
        return [("gap",z.O.lt(z.P)),("touched",z.hit.ge(0)),("covered",z.g.ge(0)),("above",z.u.ge(0)),
                ("back",z.k.ge(0)),("again",z.r.ge(0)),("finish",z.CP)]
    return [("rule",z[p.removeprefix("E_")])]


def study(f,tape,flow,fills):
    steps=[]
    move=[]
    split=[]
    index=tape.set_index("source_id")
    for part,years in PARTS.items():
        z=f.loc[f.den.dt.year.isin(years)]
        for p in NAMES[1:]:
            b=p.removeprefix("E_")
            actual=flow[(flow.path==p)&(flow.session=="DAY")&flow.den.dt.year.isin(years)]
            require(actual.source_id.tolist()==z.source_id.tolist(),"order calendar")
            funnel=[("all",z.Q|~z.Q),("ready",z.Q),*condition(z,p),("right",z[p]),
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
                    (abs(trace.entry_gap+trace.waiting-bought.wait)<=2.e-12).all(),"price delay")
            for tag in [*LEGS,*RETRACE,*LEVEL_FIELDS]:
                sample=trace[tag].dropna()
                positive=(trace[tag+"_side"]>0).sum() if tag.endswith("_W8") else (sample>0).sum()
                move.append(dict(path=p,part=part,leg=tag,n=len(sample),positive=int(positive),
                                 sum=fsum(sample) if len(sample) else None))
            if b not in ("A","B","C"):
                continue
            flags={"below_L_open":z.O.lt(z.L),"gap":z.O.lt(z.P),"fell_later":z.O.ge(z.L)&z.C2.lt(z.L),
                   "H_lt_P":z.H.lt(z.P),"H_eq_P":z.H.eq(z.P),"H_gt_P":z.H.gt(z.P),
                   "no_9":~z.source_id.isin(index.index[index.slot9]),"g_u":z.same_g,"late_r":z.end_r,
                   "below_r":z.below_r,"moving_k":z.moved_k,"moving_r":z.moved_r,
                   "j8":z.j.eq(8),"simultaneous_ABC":z.A&z.B&z.C}
            for k in ("j","g","u","k","r","touch","break_high","hit"):
                flags.update({k+"_"+str(h):z[k].eq(h) for h in range(9)})
            if b=="C":
                for op in ("H_lt_P","H_eq_P","H_gt_P"):
                    flags["only_C_"+op]=flags[op]&~z["T"]
            for name,flag in flags.items():
                for step,test in (("right",z[p]),("submitted",z["select_"+p]),("buy",z["fill_"+p])):
                    split.append(dict(path=p,part=part,category=name,stage=step,**counts(z[flag&test])))
    return dict(funnel=pd.DataFrame(steps),price=pd.DataFrame(move),events=pd.DataFrame(split))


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
    base=rights.merge(trace[["source_id","prior_incomplete","after_old"]],on="source_id",how="left",
                      validate="one_to_one")
    base["prior_incomplete"]=base.prior_incomplete.eq(True)
    base["after_old"]=base.after_old.eq(True)
    financial=set(pd.to_datetime(primary["D"].d.unique()))
    omitted,masks=changes(family,total)
    return dict(**components(rights,trace,active,review["ranks"],family),
                **attribution(fills,active,family),**study(rights,trace,flow,fills),
                calendar=availability(base,financial),reservation=deposits(flow,fills),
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
