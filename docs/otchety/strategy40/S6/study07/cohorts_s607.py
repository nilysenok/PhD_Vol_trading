"""Financial-date effects of keeping or declining individual campaigns, with fixed-list bounds."""
from collections import defaultdict
from math import fsum
import numpy as np
import pandas as pd
from coverage_s607 import NAMES,PAIRS,EXTRA,require
from finance_s607 import FIELDS

PARTS=("R","R1","R2")
MONEY=[*FIELDS,"move","gross","K1","K5","K10"]
PERCENT=(1,5,10)


def h(n,p=5):
    return min(n,max(1,round(n*(p/100))))


def ranked(rows):
    return sorted(rows,key=lambda r:(-r["net"],r["at"],r["t"]))


def upper(pool,k,fixed,field):
    require(0<=k<=len(pool),"subset size")
    # Carry from a prior part is fixed and is never assigned another rank.
    carry=[r for r in fixed if r["carry"]]
    other=[r for r in fixed if not r["carry"]]
    if field=="K5":
        sample=ranked([*ranked(pool)[:k],*other])
        return fsum(r["net"] for r in sample[h(len(sample)):]+carry)
    return fsum([*sorted((x[field] for x in pool),reverse=True)[:k],*(x[field] for x in fixed)])


def values(rows,key):
    return fsum(x[key] for x in rows)


def terms(fills,active,ranks,part):
    finance=active if part=="R" else active[active.part==part]
    catalog={(r.path,r.ticker,r.vhod):r for r in ranks.loc[ranks.part==part].itertuples()}
    result={name:{} for name in NAMES}
    lookup={r.Index:r for r in fills.itertuples()}
    payments=defaultdict(list)
    for idx,*v in finance[["id","date",*FIELDS]].itertuples(index=False,name=None):
        payments[idx].append(tuple(v))
    for key,ledger in payments.items():
        trade=lookup[key]
        p,t,at=trade.path,trade.t,trade.entry
        carry=part=="R2" and trade.part=="R1"
        cash={k:fsum(v[j] for v in ledger) for j,k in enumerate(FIELDS,1)}
        a=catalog.pop((p,t,at),None)
        require((a is None)==carry,"unranked trade")
        if not carry:
            require(abs(a.value-cash["net"])<=2e-12,"rank value")
            cash["net"]=float(a.value)
        gross=cash["net"]+cash["fee"]
        move=fsum(cash[k] for k in ("gn","gi","b"))
        require(abs(move+cash["dv"]-gross)<=2e-12 and
                abs(cash["net"]-cash["rf"]-cash["xs"])<=2e-12,"campaign posting")
        price=float(trade.price)
        # Compare actual daily postings, including exposure cost, before using a frozen-list bound.
        tape=tuple(ledger)
        item=dict(**cash,t=t,at=at,price=price,exit=trade.exit,carry=carry,move=move,gross=gross,
                  session=trade.session,rank=int(a.rank) if a is not None else 0,
                  removed=bool(a is not None and a.removed),tape=tape)
        require((t,at) not in result[p],"repeated entry")
        result[p][t,at]=item
    require(not catalog,"unmatched rank")
    for book in result.values():
        ordered=ranked(r for r in book.values() if not r["carry"])
        require(all(r["rank"]==i and r["removed"]==(i<=h(len(ordered)))
                    for i,r in enumerate(ordered,1)),"top order")
        for r in book.values():
            for n in PERCENT:
                r["K"+str(n)]=0. if 0<r["rank"]<=h(len(ordered),n) else r["net"]
    return result


def compare_days(left,right):
    shared=sorted(left.keys()&right.keys())
    for k in shared:
        x,y=left[k],right[k]
        require(x["price"]==y["price"] and x["session"]==y["session"] and
                (x["exit"]==y["exit"] or pd.isna(x["exit"]) and pd.isna(y["exit"])),"common price or exit")
        require(all(abs(x[z]-y[z])<=2e-12 for z in ("net","gross","move","dv","fee")),"common posting")
    return dict(common=len(shared),added=len(left)-len(shared),lost=len(right)-len(shared),
                rank_changed=sum(left[k]["rank"]!=right[k]["rank"] for k in shared),
                out_changed=sum(left[k]["removed"]!=right[k]["removed"] for k in shared),
                posting_changed=sum(left[k]["tape"]!=right[k]["tape"] for k in shared),
                cost_changed=sum(left[k]["rf"]!=right[k]["rf"] for k in shared))


def bounds(left,right,stats,queue_changed=False):
    selected=lambda r:r["session"]=="DAY" and not r["carry"]
    fixed={k for k,r in right.items() if not selected(r)}
    n=len(right)-len(fixed)
    k=sum(selected(r) for r in left.values())
    status="conditional"
    if stats["added"]:
        status="new_entry"
    elif fixed!={j for j,r in left.items() if not selected(r)}:
        status="night_or_carry_changed"
    elif queue_changed:
        status="queue_changed"
    elif stats["cost_changed"]:
        status="funding_changed"
    elif stats["posting_changed"] or any(left[i]["net"]!=right[i]["net"] for i in left):
        status="posting_changed"
    out=dict(n=n,k=k,fixed=len(fixed),b=sum(not right[j]["carry"] for j in fixed),status=status)
    for metric in ("move","net","xs","K5"):
        value=None
        if status=="conditional":
            value=upper([r for r in right.values() if selected(r)],k,[right[i] for i in fixed],metric)
            require(values(left.values(),metric)<=value+2e-12,"ceiling")
        out["upper_"+metric]=value/17 if value is not None else None
    return out


def bridge(fills,active,ranks,flow,rights):
    common=[]
    effects=[]
    clocks=[]
    totals=[]
    req=flow.loc[flow.allowed].copy()
    req["part"]=np.where(req.den.dt.year<2019,"R1","R2")
    for part in PARTS:
        groups=terms(fills,active,ranks,part)
        requests=req if part=="R" else req.loc[req.part==part]
        reasons=requests.groupby(["path","session"]).size().to_dict()
        for p,index in groups.items():
            items=list(index.values())
            buys=[r for r in items if not r["carry"]]
            totals.append(dict(path=p,part=part,buys=len(buys),carry=len(items)-len(buys),
                    rights_day=reasons.get((p,"DAY"),0),rights_night=reasons.get((p,"NIGHT"),0),
                    **{"h"+str(i):h(len(buys),i) for i in PERCENT},
                    **{k:values(items,k)/17 for k in MONEY}))
            clock=defaultdict(list)
            for x in items:
                sale=x["exit"]
                if x["carry"]:
                    origin="prior"
                else:
                    origin=x["at"].strftime("%H:%M")
                end="marked" if pd.isna(sale) else ("next_part" if part=="R1" and sale.year>=2019
                                                      else sale.strftime("%H:%M"))
                clock[x["session"],origin,end].append(x)
            for (session,entry,sale),rows in sorted(clock.items()):
                clocks.append(dict(path=p,part=part,session=session,entry=entry,sale=sale,n=len(rows),
                                   sides=round(values(rows,"fee")/.0005),net=values(rows,"net")/17))
        z=rights if part=="R" else rights[(rights.den.dt.year<=2018)==(part=="R1")]
        for a,b in PAIRS+EXTRA:
            left,right=groups[a],groups[b]
            fields=dict(a=a,control=b,part=part)
            stats=compare_days(left,right)
            retained=sorted(left.keys()&right.keys())
            add=[left[k] for k in sorted(left.keys()-right.keys())]
            lost=[right[k] for k in sorted(right.keys()-left.keys())]
            change={}
            for metric in MONEY:
                gain=values(add,metric)
                miss=values(lost,metric)
                altered=fsum(left[k][metric]-right[k][metric] for k in retained)
                delta=values(left.values(),metric)-values(right.values(),metric)
                require(abs(delta-(gain-miss+altered))<=2.e-12,"decomposition")
                change[metric]=altered
                effects.append(dict(**fields,metric=metric,added=gain/17,lost=miss/17,
                                    common=altered/17,delta=delta/17))
            slot=int((z["free_"+a]!=z["free_"+b]).sum())
            night=0
            if a.startswith("E_"):
                night=int(((z["ask_night_"+a]!=z["ask_night_"+b])|(z["night_"+a]!=z["night_"+b])).sum())
            common.append(dict(**fields,**stats,slot_changed=slot,night_changed=night,
                               skips_only=not add and change["net"]==0. and not stats["posting_changed"],
                               **bounds(left,right,stats,bool(slot or night))))
    require(len(common)==123 and len(totals)==75,"all pairs")
    return dict(lists=pd.DataFrame(common),effects=pd.DataFrame(effects),ranked=pd.DataFrame(totals),
                clock=pd.DataFrame(clocks,columns="path part session entry sale n sides net".split()))
