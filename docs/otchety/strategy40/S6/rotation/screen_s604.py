"""Twenty-five specified contrasts, joint masks, direct effects and unsplit portfolios."""
import math
import numpy as np
import pandas as pd
from coverage_s604 import NAMES,PAIRS,rights,support,group
from events_s604 import require,YEARS
from effects_s604 import evidence,direct,earnings
from screen01 import PARTS,kernel,axes_author,axes_peer,valid_key
from parts01 import reconcile
from matched_s604 import match,CONTROLS


def analyze(books,role,total=None):
    paths={p:books[p]["primary"]["tables"] for p in NAMES}
    f=rights(paths)
    groups=support(f,role)
    panels,ranks={},[]
    for p,item in paths.items():
        panels[p],rank=reconcile(item,role)
        ranks.append(rank.assign(path=p))
    ranked=pd.concat([x for x in ranks if len(x)] or ranks[:1],ignore_index=True)
    stats=family(panels,role,total)
    stats["match"]=match(f,ranked,role)
    for part in PARTS:
        for x,control in CONTROLS.items():
            for side in ("left","right"):
                rec=stats["match"][x+"_"+part]["all"][side]
                groups.append(group(x,control,part,"D_"+side,rec["dates"],rec["papers"],rec["buys"]))
    data=evidence(paths,f,ranked,role)
    extra,detail=direct(data,role)
    groups.extend(extra)
    stats.update(**detail,earnings=earnings(data,panels,role))
    stats["long"]=dict((p,int(paths[p]["campaigns"].over6.sum())) for p in NAMES[1:])
    require(len(groups)==192,"mandatory tests")
    return dict(rights=f,support=pd.DataFrame(groups),ranks=ranked,effects=data,
                panels=pd.concat([x.assign(path=p) for p,x in panels.items()],ignore_index=True)),stats

def family(panels,role,total=None):
    """Each native panel is 17 x financial dates. K already subtracts that part's top campaigns."""
    method = kernel(role)
    require(total is None or type(total) is int and total>=20744,"count")
    require(set(panels)==set(NAMES),"all nineteen books")
    calendar = None
    vectors = {}
    for name in NAMES:
        d = panels[name]
        valid_key(d)
        axis = pd.DatetimeIndex(d.den.unique()).sort_values()
        require(set(axis.year)==set(YEARS) and (calendar is None or axis.equals(calendar))
                and len(d)==len(axis)*17,"calendar")
        calendar = axis
        require(all(d[f].dtype==np.dtype(float) for f in ("X","K"))
                and np.isfinite(d[["X","K"]].to_numpy()).all(),"money")
        vectors[name] = (axes_author if role=="author" else axes_peer)(d)
    rows = {}
    for a,b in PAIRS:
        for part in PARTS:
            for field in ("X","K"):
                key = f"S6-04:{a}~{b}:{part}:{field}"
                u,v = vectors[a][part,field],vectors[b][part,field]
                delta = [x-y for x,y in zip(u,v)]
                if role=="independent":
                    row = method.describe(delta)
                else:
                    row = dict(Y=method.margin(delta[:7]),P=method.margin(delta[7:]),
                               q=list(map(method.quantize,delta[:7])),
                               halves=[math.fsum(delta[:4]),math.fsum(delta[4:7])])
                for side in ("Y","P"):
                    obj = row[side]
                    obj["mass"] = list(map(abs,obj["values"]))
                    obj["changes"] = [j for j,x in enumerate(obj["drop"])
                                      if method.sign(x)!=method.sign(obj["total"])]
                require(abs(row["Y"]["total"]-row["P"]["total"])<=2e-12,"inconsistent axes")
                row["lhs"] = math.fsum(u[:7])*100
                row["rhs"] = math.fsum(v[:7])*100
                row["pp"] = row["Y"]["total"]*100
                require(abs(row["lhs"]-row["rhs"]-row["pp"])<=2e-10,"contrast sum")
                row["money"] = "PASS" if row["pp"]>0 else "REJECT"
                rows[key]=row
    require(len(rows)==100,"100 contrasts")
    grids = {}
    for count in (7,4):
        if role=="author":
            completed = []
            grid = method.grid(rows,count,completed)
            require(completed==sorted(rows),"contrast lost")
        else:
            grid = method.grid(rows,count)
        for key,row in grid["rows"].items():
            active = (4 if ":R1:" in key else 3) if count==7 else 2
            require(2**(count-active)<=row["n"]<=row["nmax"]<=grid["L"],"mask floor")
            row["current"] = None if total is None else min(grid["L"],total*row["n"])
        grids["B"+str(count)] = grid
    return dict(rows=rows,grids=grids,N=total)
