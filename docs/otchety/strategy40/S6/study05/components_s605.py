"""Financial components of D and coverage in both original orientations."""
from fractions import Fraction as Q
from math import fsum
import pandas as pd
from source_s605 import NAMES,require
from matched_s605 import MATCHES,match

FIELDS=("gn","gi","b","dv","fee","rf","net","xs")


def components(f,ranks,primary,family):
    require(match(f,ranks,"independent")==family["match"],"match from saved campaigns")
    details,breakdown=[],[]
    daily=primary["D"]
    for a,b in MATCHES:
        money=daily.loc[daily.i==NAMES.index(b)].copy()
        money["d"]=pd.to_datetime(money.d)
        panels={name:g.set_index("d").sort_index() for name,g in money.groupby("t")}
        entries=ranks[(ranks.path==b)&(ranks.part!="R")]
        signals=f.loc[f["fill_"+b]].set_index(["ticker","den"])
        require(len(entries)==len(signals) and signals.index.is_unique,"D ledger")
        pairs={"R1":[],"R2":[]}
        for r in entries.itertuples():
            first=r.vhod.normalize()
            row=signals.loc[(r.ticker,first)]
            require(row.part==r.part and first<=r.day and (r.day.year<2019)==(r.part=="R1"),"mark")
            days=panels[r.ticker].loc[first:r.day]
            flow=tuple(fsum(days[k]) for k in FIELDS)
            require(abs(flow[-2]-r.value)<2.e-12,"D campaign net")
            label=r.ticker,int(row["band_"+a[0]])
            g=int(not row[a])
            pairs[r.part].append((label,g,flow))
        for part in pairs:
            s=family["match"][a+"_"+b+"_"+part]["all"]
            m=s["weight"]
            cells={(t,k):(j,l,n) for t,k,j,l,n in s["inventory"]}
            data=dict(a=a,b=b,part=part,weight=m,D=s["D"],m1=s["m1"],m2=s["m2"])
            for side in ("left","right"):
                z=s["breakdown_"+side]
                for stage in ("before","kept","lost","weighted"):
                    total=z["all"][stage]
                    for k in ("mass","net","loss","buys"):
                        v=fsum(z[orient][stage][k] for orient in ("minus","plus","other"))
                        require(abs(v-total[k])<=2.e-12,"orientation totals")
                    for orient,stats in z.items():
                        item=stats[stage]
                        share=item["mass"]/total["mass"] if total["mass"] else None
                        contribution=10000*item["net"]/total["mass"] if total["mass"] else None
                        breakdown.append(dict(a=a,b=b,part=part,side=side,stage=stage,
                                              orientation=orient,share=share,bp=contribution,**item))
            flow=[(Q(cells[key][2],cells[key][g])*(1-2*g),x) for key,g,x in pairs[part] if key in cells]
            require(sum(w for w,x in flow if w>0)==m and sum(w for w,x in flow)==0,"balance weights")
            for j,k in enumerate(FIELDS):
                data[k]=10000*fsum(float(w)*x[j] for w,x in flow)/m if m else None
            if m:
                require(abs(data["net"]-data["D"])<=2.e-8 and
                        abs(fsum(data[k] for k in FIELDS[:4])-data["fee"]-data["net"])<=2.e-8 and
                        abs(data["net"]-data["rf"]-data["xs"])<=2.e-8,"D money")
            details.append(data)
    require(len(details)==14 and len(breakdown)==448,"groups")
    return pd.DataFrame(details),pd.DataFrame(breakdown)
