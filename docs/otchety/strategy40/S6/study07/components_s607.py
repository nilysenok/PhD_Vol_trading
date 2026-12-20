"""Both outcomes at control fills, surviving cells, orientation losses and common weights."""
from fractions import Fraction as Q
from math import fsum
import numpy as np
import pandas as pd
from coverage_s607 import MATCHES,PARTS,require
from trace_s607 import LEVEL_FIELDS
from finance_s607 import FIELDS
from matched_s607 import boundaries

BALANCE=["width","location","jump","w_position","entry_H2","entry_C14"]
MONEY=[*FIELDS,"gross","move"]


def states(r,center):
    labels=list(boundaries(r,center))
    labels.append("free" if r.free else "blocked")
    labels.append("same_buy" if r.filled else "no_buy")
    if center=="A":
        labels.extend("w"+str(j)+"_"+where for j,where in enumerate(
            ("inside" if getattr(r,"straddle"+str(i)) else
             "touch" if "0" in signs else "above" if signs=="----" else "below"
             for i,signs in ((1,r.signs[:4]),(2,r.signs[4:]))),1))
        labels.append("S_forced" if r.AP and r.straddle2 else "not_forced")
    elif center=="B":
        labels.append("old_flat" if r.H1==r.L1 else "old_nonflat")
    else:
        labels+=["cross9" if r.signs[3]!=r.signs[4] else "same9",
                 "same_counts" if r.p1==2 and r.p2==3 and "0" not in r.signs else "other_counts"]
    return labels


def purchases(a,b,part,rights,trace,active,ranks):
    chosen=ranks[(ranks.path==b)&(ranks.part==part)].copy()
    chosen=chosen[chosen.vhod.dt.hour.eq(12)] if len(chosen) else chosen
    selected=rights.loc[rights["fill_"+b]&rights.den.dt.year.isin(PARTS[part])]
    tagged=selected.assign(free=selected["free_"+a],side=(~selected[a]).astype(int),filled=selected["fill_"+a])
    slots=tagged.set_index(["ticker","den"])
    panel=active[(active.path==b)&(active.part==part)&(active.session=="DAY")]
    daily={t:g.set_index("date").sort_index() for t,g in panel.groupby("t")}
    result=[]
    require(len(chosen)==len(slots) and slots.index.is_unique,"D ledger")
    for x in chosen.itertuples():
        day=x.vhod.normalize()
        r=slots.loc[(x.ticker,day)]
        key=x.ticker,int(r.cell)
        cash=daily[x.ticker].loc[day:x.day]
        values={k:fsum(cash[k]) for k in FIELDS}
        require(day<=x.day and len(cash) and abs(values["net"]-x.value)<=2.e-12,"campaign split")
        values.update(net=x.value,gross=x.value+values["fee"],move=fsum(values[k] for k in ("gn","gi","b")))
        item=trace.loc[r.source_id]
        require(item.available and bool(r.filled)==(r.free and not r.side),"free and filled")
        values.update({k:item[k] for k in BALANCE})
        result.append((key,day,int(r.side),values,states(r,a[-1])))
    return result


def detail(rows,weights,fields):
    mass=sum(weights,Q())
    stats=dict(buys=len(rows),papers=len({r[0][0] for r in rows}),dates=len({r[1] for r in rows}),mass=float(mass))
    for k in fields:
        factor=10000 if k in MONEY else 1
        stats[k]=factor*fsum(float(w)*z[3][k] for z,w in zip(rows,weights))/float(mass) if mass else None
    return stats


def distribution(group,weights,key):
    pairs=sorted((r[3][key],Q(w)) for r,w in zip(group,weights))
    mass=sum(weights,Q())
    def quantile(p):
        current=Q()
        for value,w in pairs:
            current+=w
            if 100*current>=p*mass:
                return value
    return {"q"+str(p):quantile(p) for p in (10,50,90)}


def components(f,tape,active,ranks,family):
    matches,variables,strata,clocks,shapes=[],[],[],[],[]
    trace=tape.set_index("source_id")
    for a,b in MATCHES:
        for part in PARTS:
            key=dict(a=a,control=b,part=part)
            ref=family["match"][f"{a}~{b}:{part}"]["all"]
            m=ref["weight"]
            cells={(t,k):(l,r,n) for t,k,l,r,n in ref["inventory"]}
            data=purchases(a,b,part,f,trace,active,ranks)
            rows=[]
            for side,label in enumerate(("left","right")):
                all_rows=[r for r in data if r[2]==side]
                kept=[r for r in all_rows if r[0] in cells]
                ws=[Q(cells[r[0]][2],cells[r[0]][side]) for r in kept]
                require(sum(ws)==m and len(kept)==ref[label]["buys"] and len(all_rows)==ref["all_"+label]["buys"],
                        "coverage totals")
                for stage,group,weights in (("before",all_rows,[1]*len(all_rows)),("kept",kept,[1]*len(kept)),
                                            ("weighted",kept,ws)):
                    stats=detail(group,weights,[*MONEY,*BALANCE])
                    meta=dict(**key,side=label,stage=stage)
                    variables.append(dict(**meta,**stats))
                    for metric in BALANCE:
                        shapes.append(dict(**meta,field=metric,mean=stats[metric],
                                           **distribution(group,weights,metric)))
                    if stage=="weighted":
                        rows.append(stats)
                    tags={t for r in data for t in r[-1]}|{"free","blocked","same_buy","no_buy"}
                    for tag in sorted(tags):
                        ix=[j for j,r in enumerate(group) if tag in r[-1]]
                        sub=detail([group[j] for j in ix],[weights[j] for j in ix],["net","move"])
                        clocks.append(dict(**meta,tag=tag,**sub))
                counts={}
                for r in all_rows:
                    counts.setdefault(r[0],[]).append(r)
                for (name,k),items in sorted(counts.items()):
                    mass=cells.get((name,k),(0,0,0))[-1]
                    stats=detail(items,[1]*len(items),["net","move",*BALANCE])
                    strata.append(dict(**key,side=label,ticker=name,band=k,n=len(items),weight=mass,
                                      **{metric:stats[metric] for metric in ("net","move",*BALANCE)}))
            values=dict(**key,weight=m)
            for k in MONEY+BALANCE:
                values[k]=rows[0][k]-rows[1][k] if m else None
            for tag in ("move","net"):
                original=ref[tag]["original"]
                for k in ("D","m1","m2"):
                    values[tag+"_"+k]=original[k]
                if m:
                    require(all(abs(x-original[k])<=2.e-8 for x,k in zip(
                        (values[tag],rows[0][tag],rows[1][tag]),("D","m1","m2"))),"weighted outcome")
            if m:
                require(abs(values["move"]+values["dv"]-values["gross"])<2.e-8 and
                        abs(values["gross"]-values["fee"]-values["net"])<2.e-8 and
                        abs(values["net"]-values["rf"]-values["xs"])<2.e-8,"matched money")
            matches.append(values)
    require(len(matches)==24 and len(variables)==144 and len(shapes)==864,"D groups")
    names="a control part side ticker band n weight net move".split()+BALANCE
    return dict(matched=pd.DataFrame(matches),strata=pd.DataFrame(strata,columns=names),
                means=pd.DataFrame(variables),distribution=pd.DataFrame(shapes),boundaries=pd.DataFrame(clocks))
