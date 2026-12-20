"""Conditional contrasts on control fills. Deletions recompute the actual cell overlap."""
from fractions import Fraction as Q
from math import isfinite
from coverage_s607 import MATCHES,PARTS,require,STEP
from screen01 import SYMBOLS
from matched_s606 import by_cells,by_purchase,measure,breakdown

AXES=("move","net")
METHODS=("original","fresh","exact")


def boundaries(r,tag):
    if tag=="A":
        return ("above" if r.shrink_top>0 else "tie_top" if not r.shrink_top else "wide_top",
                "below" if r.shrink_bottom>0 else "tie_bottom" if not r.shrink_bottom else "wide_bottom",
                "first_inside" if r.straddle1 else "first_out",
                "second_inside" if r.straddle2 else "second_below" if r.signs[4:].count("-")==4 else
                "second_above" if r.p2==4 else "touch")
    if tag=="B":
        return ("old_high_"+str(r.roof),"old_low_"+str(r.floor),
                "above_H1" if r.close_break>0 else "not_above_H1",
                "H1_gt_L2" if r.reach>0 else "H1_le_L2")
    return ("orientation_"+str(r.orient),"pluses_"+str(r.p2),
            "tie" if "0" in r.signs[5:7] else "strict",
            "change" if r.signs[3]!=r.signs[4] else "unchanged")


def extract(f,charges,center,control,part):
    z=f[f["fill_"+control]&f.den.dt.year.isin(PARTS[part])]
    fills=charges[(charges.path==control)&(charges.part==part)]
    if len(fills):
        fills=fills[fills.entry-fills.entry.dt.normalize()==76*STEP]
    trades={(t.ticker,t.entry):t for t in fills.itertuples()}
    require(len(z)==len(trades)==len(fills),"missing or duplicate control fill")
    result=[]
    fields=["ticker","den","cell","shrink_top","shrink_bottom","straddle1","straddle2","reach",
            "roof","floor","signs","p2","orient","close_break",center]
    for r in z[fields].itertuples(index=False):
        trade=trades.pop((r.ticker,r.den+76*STEP))
        require(1<=r.cell<=4 and all(isfinite(x) for x in
                (trade.original,trade.fresh,trade.move,trade.move_fresh)),"stratum")
        result.append((r.ticker,r.den,r.cell,int(not getattr(r,center)),
                       float(trade.original),float(trade.fresh),Q(trade.exact),boundaries(r,center[-1]),
                       float(trade.move),float(trade.move_fresh),Q(trade.move_exact)))
    require(not trades,"extra fill")
    return result


def estimate(amounts,mass):
    result={}
    signs=[]
    for i,method in enumerate(METHODS):
        a,b=[part[i]*10000/mass if mass else None for part in amounts]
        effect=a-b if mass else None
        sign=None if effect is None else int(effect>0)-int(effect<0)
        result[method]=dict(m1=float(a) if mass else None,m2=float(b) if mass else None,
                            D=float(effect) if mass else None,sign=sign,
                            sums=[str(part[i]) for part in amounts])
        signs.append(sign)
    result["stable"]=len(set(signs))==1 if mass else None
    result["sign"]=signs[0]
    return result


def summary(rows,role,details=False):
    dispatch={"author":by_cells,"independent":by_purchase}[role]
    price=[r[:4]+r[8:11]+(r[7],) for r in rows]
    cells,net=dispatch(rows)
    other,changes=dispatch(price)
    require(cells==other,"different support for D")
    mass=sum(sizes[2] for sizes in cells.values())
    data=dict(weight=mass,net=estimate(net,mass),move=estimate(changes,mass))
    if details:
        data["inventory"]=[[t,c,*cells[t,c]] for t,c in sorted(cells)]
    for i,side in enumerate(("left","right")):
        all_rows=[r for r in rows if r[3]==i]
        kept=[r for r in all_rows if (r[0],r[2]) in cells]
        data["all_"+side]=measure(all_rows)
        data[side]=measure(kept)
        data[side]["enough"]=data[side]["dates"]>=20 and data[side]["papers"]>=5
        if details:
            data["net"]["boundary_"+side]=breakdown(all_rows,cells)
            data["move"]["boundary_"+side]=breakdown([r for r in price if r[3]==i],cells)
    return data


def conservation(tests,years):
    full=tests["all"]
    count=len(SYMBOLS)-1
    mass=full["weight"]
    require(sum(tests[name]["weight"] for name in SYMBOLS)==count*mass,"name masses")
    require(sum(tests[str(y)]["weight"] for y in years)<=(len(years)-1)*mass,"year masses")
    for symbol in SYMBOLS:
        expected=sum(rec[-1] for rec in full["inventory"] if rec[0]==symbol)
        require(mass-tests[symbol]["weight"]==expected,"individual name mass")
    for side in ("left","right"):
        require(sum(tests[t][side]["buys"] for t in SYMBOLS)==count*full[side]["buys"],
                "purchase lost on deletion")
    for tag in AXES:
        for method in METHODS:
            for i in range(2):
                num=Q(full[tag][method]["sums"][i])
                require(sum(Q(tests[t][tag][method]["sums"][i]) for t in SYMBOLS)==count*num,
                        "numerator lost on deletion")


def match(f,charges,role):
    result={}
    for part,years in PARTS.items():
        for a,b in MATCHES:
            items=extract(f,charges,a,b,part)
            tests={"all":summary(items,role,True)}
            for y in years:
                tests[str(y)]=summary([r for r in items if r[1].year!=y],role)
            for name in SYMBOLS:
                tests[name]=summary([r for r in items if r[0]!=name],role)
            conservation(tests,years)
            result[f"{a}~{b}:{part}"]=tests
    require(len(result)==24 and sum(map(len,result.values()))==516,"D inventory")
    return result
