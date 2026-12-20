"""Measure selection on actual control entries, with independent coverage and amount identities."""
from fractions import Fraction as Q
from math import fsum
import numpy as np
import pandas as pd
from coverage_s606 import MATCHES,PARTS,require
from trace_s606 import LEVELS
from finance_s606 import FIELDS

LEVEL_FIELDS=[k+"_"+s for k in ("decision","entry") for s in LEVELS]
BREAKS=["H_le_L","F_ge_L","H_ge_U","H_le_P","j8","earlier","g_eq_u","r_at_end","r_below_P"]


def states(r):
    flags=[r.H<=r.L,r.F>=r.L,r.H>=r.U,r.H<=r.P,r.j==8,0<=r.j<8,
           r.u>=0 and r.g==r.u,r.r==8,r.below_r]
    labels=[name for name,ok in zip(BREAKS,flags) if ok]
    labels+=["free" if r.free else "blocked","O_lt_P" if r.O<r.P else "O_eq_P" if r.O==r.P else "O_gt_P",
             "inside" if r.Z else "outside"]
    return labels+[k+"_"+str(getattr(r,k)) for k in ("j","g","u","k","r") if getattr(r,k)>=0]


def purchases(a,b,part,rights,trace,active,ranks):
    chosen=ranks[(ranks.path==b)&(ranks.part==part)].copy()
    chosen=chosen[chosen.vhod.dt.hour.eq(11)] if len(chosen) else chosen
    selected=rights.loc[rights["fill_"+b]&rights.den.dt.year.isin(PARTS[part])]
    tagged=selected.assign(free=selected["free_"+a],side=(~selected[a]).astype(int),
                           band=selected[a[-1]+"_cell"])
    slots=tagged.set_index(["ticker","den"])
    panel=active[(active.path==b)&(active.part==part)&(active.session=="DAY")]
    daily={t:g.set_index("date").sort_index() for t,g in panel.groupby("t")}
    result=[]
    require(len(chosen)==len(slots) and slots.index.is_unique,"D ledger")
    for x in chosen.itertuples():
        day=x.vhod.normalize()
        r=slots.loc[(x.ticker,day)]
        key=x.ticker,int(r.band)
        cash=daily[x.ticker].loc[day:x.day]
        values={k:fsum(cash[k]) for k in FIELDS}
        require(day<=x.day and len(cash) and abs(values["net"]-x.value)<=2.e-12,"campaign split")
        values.update(net=x.value,gross=x.value+values["fee"])
        item=trace.loc[r.source_id]
        require(item.available,"entry without open")
        values.update({k:item[k] for k in LEVEL_FIELDS})
        result.append((key,day,int(r.side),values,states(r)))
    return result


def detail(rows,weights,fields):
    mass=sum(weights,Q())
    stats=dict(buys=len(rows),papers=len({r[0][0] for r in rows}),dates=len({r[1] for r in rows}),mass=float(mass))
    for k in fields:
        stats[k]=10000*fsum(float(w)*z[3][k] for z,w in zip(rows,weights))/float(mass) if mass else None
    return stats


def components(f,tape,active,ranks,family):
    matches=[]
    variables=[]
    strata=[]
    clocks=[]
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
                    stats=detail(group,weights,[*FIELDS,"gross",*LEVEL_FIELDS])
                    variables.append(dict(**key,side=label,stage=stage,**stats))
                    if stage=="weighted":
                        rows.append(stats)
                    tags=set(t for r in all_rows for t in r[-1])
                    if a[-1]=="B":
                        tags.update(("j8","earlier"))
                    if a[-1]=="A":
                        tags.update(("H_le_L","F_ge_L"))
                    for tag in sorted(tags):
                        ix=[j for j,r in enumerate(group) if tag in r[-1]]
                        sub=detail([group[j] for j in ix],[weights[j] for j in ix],["net"])
                        clocks.append(dict(**key,side=label,stage=stage,tag=tag,**sub))
                counts={}
                for r in all_rows:
                    counts.setdefault(r[0],[]).append(r)
                for (name,k),items in sorted(counts.items()):
                    mass=cells.get((name,k),(0,0,0))[-1]
                    value=fsum(x[3]["net"] for x in items)*10000/len(items)
                    strata.append(dict(**key,side=label,ticker=name,band=k,n=len(items),weight=mass,
                                  mean=value,contribution=value*mass/m if m else None))
            values=dict(**key,weight=m,D=ref["original"]["D"],m1=ref["original"]["m1"],m2=ref["original"]["m2"])
            for k in FIELDS+["gross"]:
                values[k]=rows[0][k]-rows[1][k] if m else None
            if m:
                require(abs(values["D"]-values["net"])<2.e-8 and
                        abs(fsum(values[k] for k in FIELDS[:4])-values["gross"])<2.e-8 and
                        abs(values["net"]-values["rf"]-values["xs"])<2.e-8,"matched money")
            matches.append(values)
    require(len(matches)==24 and len(variables)==144,"D groups")
    return dict(matched=pd.DataFrame(matches),strata=pd.DataFrame(strata,columns=
           "a control part side ticker band n weight mean contribution".split()),
           means=pd.DataFrame(variables),boundaries=pd.DataFrame(clocks))
