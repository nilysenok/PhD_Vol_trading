"""Reconcile D against per-day money, including marked campaigns in the entry half."""
from collections import defaultdict
from fractions import Fraction
from math import fsum
import pandas as pd
from events_s604 import NAMES,require
from matched_s604 import CONTROLS

FIELDS=("gn","gi","b","dv","fee","rf","net","xs")


def components(f,ranks,primary,matched):
    daily=primary["D"]
    totals={}
    for center,control in CONTROLS.items():
        d=daily[daily.i==NAMES.index(control)].copy()
        d["d"]=pd.to_datetime(d.d)
        panels={name:frame.set_index("d").sort_index() for name,frame in d.groupby("t")}
        entries=ranks[(ranks.path==control)&(ranks.part!="R")]
        signals=f.loc[f["fill_"+control]].set_index(["ticker","den"])
        require(len(entries)==len(signals) and signals.index.is_unique,"D ledger")
        pairs=defaultdict(list)
        for r in entries.itertuples():
            first=r.vhod.normalize()
            row=signals.loc[(r.ticker,first)]
            require(row.part==r.part and first<=r.day and (r.day.year<2019)==(r.part=="R1"),"mark")
            if center=="W" and not (row.both_internal and row.HB!=row.ZB):
                continue
            days=panels[r.ticker].loc[first:r.day]
            flow=tuple(fsum(days[k]) for k in FIELDS)
            require(abs(flow[-2]-r.value)<2.e-12,"D campaign net")
            pairs[r.part,r.ticker,int(row.quarter),int(not row["HB" if center=="W" else center])].append((float(r.value),flow))
        for part in ("R1","R2"):
            saved=matched[center+"_"+part]["all"]
            cells=[]
            for key,yes in pairs.items():
                p,name,q,side=key
                if p!=part or side!=0:
                    continue
                no=pairs.get((p,name,q,1))
                if no:
                    cells.append((min(len(yes),len(no)),yes,no))
            size=sum(x[0] for x in cells)
            require((size,len(cells))==(saved["weight"],saved["cells"]),"D weight")
            detail={}
            for side in range(2):
                vec=[z[0] for k,items in pairs.items() if k[0]==part and k[-1]==side for z in items]
                detail["before_"+str(side+1)]=10000*fsum(vec)/len(vec) if vec else None
            if not size:
                require(saved["D"] is None and saved["sign"] is None,"empty support")
            else:
                amounts=[]
                for idx in (1,2):
                    amount=sum((c[0]*sum(Fraction(x[0]) for x in c[idx])/len(c[idx])
                               for c in cells),Fraction())*10000/size
                    amounts.append(amount)
                    require(float(amount)==saved["m"+str(idx)],"D stratum average")
                delta=amounts[0]-amounts[1]
                require(saved["D"]==float(delta) and saved["sign"]==(delta>0)-(delta<0),"D exact sign")
                for i,k in enumerate(FIELDS):
                    def term(c,which):
                        return fsum(x[1][i] for x in c[which])/len(c[which])
                    detail["diff_"+k]=10000*fsum(c[0]*(term(c,1)-term(c,2)) for c in cells)/size
                rebuilt=fsum(detail["diff_"+k] for k in FIELDS[:4])-detail["diff_fee"]
                require(abs(rebuilt-detail["diff_net"])<=2.e-8 and
                        abs(detail["diff_net"]-float(delta))<=2.e-8 and
                        abs(detail["diff_net"]-detail["diff_rf"]-detail["diff_xs"])<=2.e-8,"D money")
            totals[center,part]=detail
    return totals
