"""Reconcile whole-book changes at actual evening fills with separate direct and later events."""
from math import fsum
import numpy as np
import pandas as pd
from coverage_s607 import NAMES,require
from cohorts_s607 import PARTS


MEASURES=("gross","net","xs","rf","fee")
GROUPS=("common","failed_day","sold_day","held_day","chain_loss","chain_gain","other_day")
DIRECT=GROUPS[1:4]


def changes(table,ids):
    return {k:fsum(table.loc[table.source_id.isin(ids),k]) for k in MEASURES}


def compare_common(old,new,active):
    """Count changes by matched entry. Offsetting changes cannot certify a fixed tape."""
    def rows(x):
        require(not x.source_id.duplicated().any(),"duplicate common evening")
        return {r.source_id:r for r in x.itertuples()}
    left,right=rows(old),rows(new)
    same=left.keys()&right.keys()
    if not same:
        return 0,0
    ids={r.Index for k in same for r in (left[k],right[k])}
    tapes={i:[] for i in ids}
    for r in active.loc[active.id.isin(ids)].itertuples():
        tapes[r.id].append((r.date,r.fee,r.net,r.rf,r.xs))
    require(all(tapes.values()),"missing common entries")
    costs=changed=0
    for k in same:
        a,b=left[k],right[k]
        require(a.entry==b.entry and a.price==b.price and
                (a.exit==b.exit or pd.isna(a.exit) and pd.isna(b.exit)),"common night trade")
        x,y=tapes[a.Index],tapes[b.Index]
        costs+=int(a.rf!=b.rf or [u[3] for u in x]!=[u[3] for u in y])
        changed+=int(x!=y or any(getattr(a,q)!=getattr(b,q) for q in MEASURES))
    return costs,changed


def classify(r,p):
    x=r.night_REF
    y=getattr(r,"night_"+p)
    if x and y:
        return "common"
    if not x:
        return "chain_gain" if y else "other_day"
    if not (r.free_REF and getattr(r,"free_"+p)):
        return "chain_loss"
    require(getattr(r,"select_"+p) and r.REF and not getattr(r,"ask_night_"+p),"blocked evening")
    if not getattr(r,"fill_"+p):
        return "failed_day"
    return "sold_day" if r.sold_early else "held_day"


def breakdown(flow,rights,fills,active,reserve):
    base=fills[fills.path=="REF"]
    require(base.session.eq("NIGHT").all(),"REF only")
    detail=[]
    balances=[]
    for p in NAMES[13:]:
        policy=fills[fills.path==p]
        day=policy[policy.session=="DAY"]
        night=policy[policy.session=="NIGHT"]
        decisions=flow[(flow.path==p)&(flow.session=="DAY")]
        r=rights.loc[rights.night_REF|rights["night_"+p]|rights["select_"+p]].copy()
        r["part"]=np.where(r.den.dt.year<2019,"R1","R2")
        r["sold_early"]=r.source_id.isin(day.loc[day.exit.lt(day.den+pd.Timedelta(minutes=1070)),"source_id"])
        r["label"]=[classify(row,p) for row in r.itertuples()]
        require(len(base)==r.night_REF.sum() and len(night)==r["night_"+p].sum() and
                len(day)==r["fill_"+p].sum(),"coverage of substitutions")
        for part in PARTS:
            z=r if part=="R" else r[r.part==part]
            buy=day if part=="R" else day[day.part==part]
            v=base if part=="R" else base[base.part==part]
            u=night if part=="R" else night[night.part==part]
            amounts=[]
            for kind in GROUPS:
                sub=z[z.label==kind]
                ids=set(sub.source_id)
                # A day on a key losing the previous night belongs to other_day unless directly substituted.
                days=ids if kind in DIRECT else set()
                if kind=="other_day":
                    days=set(buy.source_id)-set(z.loc[z.label.isin(DIRECT),"source_id"])
                    sub=z[z.source_id.isin(days)]
                prev,after,today=changes(v,ids),changes(u,ids),changes(buy,days)
                item=dict(path=p,part=part,group=kind,n=len(sub),dates=sub.den.nunique(),
                          tickers=sub.ticker.nunique(),buys=int(buy.source_id.isin(days).sum()))
                item["supported"]=item["dates"]>=20 and item["tickers"]>=5
                for field in MEASURES:
                    item[field+"_old"]=prev[field]/17
                    item[field+"_night"]=after[field]/17
                    item[field+"_day"]=today[field]/17
                    item[field]=fsum([today[field],after[field],-prev[field]])/17
                amounts.append(item)
                detail.append(item)
            # Entry-date attribution versus daily accounting. They only need agree on the whole horizon.
            bridge=dict(path=p,part=part)
            book=active if part=="R" else active[active.part==part]
            for k in MEASURES:
                first=fsum([*buy[k],*u[k],*(-v[k])])/17
                second=fsum(row[k] for row in amounts)
                col=book.net+book.fee if k=="gross" else book[k]
                day_value=fsum([*col[book.path==p],*(-col[book.path=="REF"])])/17
                require(abs(first-second)<=2e-12 and (part!="R" or abs(day_value-first)<=2e-12),"night bridge")
                bridge[k+"_entry"]=first
                bridge[k+"_financial"]=day_value
                bridge[k+"_carry"]=day_value-first
            actual=decisions[decisions.selected]
            if part!="R":
                actual=actual[(actual.den.dt.year<=2018)==(part=="R1")]
            excluded=set(z.loc[z.label.isin(DIRECT),"source_id"])
            change=dict(zip(buy.source_id,buy["xs"]))
            displaced={t.source_id:t.xs for t in v.itertuples() if t.source_id in excluded}
            gain=[change.get(key,0.)-displaced.get(key,0.) for key in actual.source_id]
            require(set(change)|excluded<=set(actual.source_id),"submission count")
            shortage=reserve.loc[reserve.path.isin([p,"REF"])&reserve.part.eq("R"),"negative"].sum()
            chain=z.label.isin(["chain_gain","chain_loss"]).any()
            carry=any(abs(bridge[x+"_carry"])>2.e-12 for x in MEASURES)
            costs,changed=compare_common(v,u,active)
            pending=actual.own.eq("pending").any()
            eligibility=rights if part=="R" else rights[(rights.den.dt.year<=2018)==(part=="R1")]
            movement=eligibility["free_REF"].ne(eligibility["free_"+p])
            after=eligibility["ask_night_REF"].ne(eligibility["ask_night_"+p])&~eligibility["select_"+p]
            spill=not buy.closed_same.all() or not z["free_REF"].all() or not z["free_"+p].all()
            spill=spill or movement.any() or after.any()
            status=("reserve" if shortage else "chain" if chain else "prior" if carry else "changes" if changed
                    else "pending" if pending else "occupied" if spill else "conditional")
            if status=="conditional":
                require(abs(fsum(gain)/17-bridge["xs_entry"])<=2.e-12,"separable choices")
            bridge.update(common_rf_changed=costs,common_changed=changed,
                          requests=len(gain),direct=len(excluded),direct_dates=z[z.source_id.isin(excluded)].den.nunique(),
                          direct_tickers=z[z.source_id.isin(excluded)].ticker.nunique(),status=status,
                          fixed_X=fsum(max(0.,x) for x in gain)/17 if status=="conditional" else None)
            balances.append(bridge)
    require(len(detail)==252 and len(balances)==36,"attribution dimensions")
    return dict(substitution=pd.DataFrame(detail),entry_bridge=pd.DataFrame(balances))


def threshold(fills,active):
    """Gross required from new daytime trades after funding, prior accruals and reference change."""
    rows=[]
    for p in NAMES[1:]:
        for part in PARTS:
            x=active if part=="R" else active[active.part==part]
            buy=fills[(fills.path==p)&(fills.session=="DAY")]
            if part!="R":
                buy=buy[buy.part==part]
            d=x[(x.path==p)&x.session.eq("DAY")]
            new=d[d.id.isin(buy.index)]
            old=d[~d.id.isin(buy.index)]
            n=len(buy)
            fee=fsum(new.fee)
            sides=round(fee/.0005)
            require(n<=sides<=2*n and abs(fee-.0005*sides)<=2e-12,"paid sides")
            earlier=fsum(old["xs"])
            change=0.
            if p.startswith("E_"):
                change=fsum(x.loc[(x.path==p)&x.session.eq("NIGHT"),"xs"])-fsum(x.loc[x.path=="REF","xs"])
            gross=fsum(new.net)+fee
            cost=fsum(new.rf)
            needed=fee+cost-earlier-change
            current=fsum(d["xs"])+change
            require(abs(gross-needed-current)<=2e-12,"threshold")
            row=dict(path=p,part=part,buys=n,sides=sides,carried=earlier/17,night=change/17,
                     paid=fee/17,funding=cost/17,balance=current/17,
                     breakeven=(gross-cost+earlier+change)*10000/sides if sides else None)
            for k,v in (("unit",gross),("target",needed),("gap",needed-gross)):
                row[k]=v*10000/n if n else None
            for extra in (1,5):
                row["stress"+str(extra)]=(current-extra*sides/10000)/17
            rows.append(row)
    require(len(rows)==72,"threshold inventory")
    return pd.DataFrame(rows)
