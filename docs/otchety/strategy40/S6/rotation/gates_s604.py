"""Review independent root decisions and preserve the distinct failure of each test."""
from coverage_s604 import CENTERS,PAIRS,PARTS,require,NESTED,EXITS,ADDED,WEIGHT,ACTIVE
from matched_s604 import CONTROLS
from gates_s6 import score,CONTROL


def contains(x,p):
    return p.removeprefix("E_") in (x,"H"+x) or p=="W" and x=="B"


def mandatory():
    core=[(a,b,k) for a,b in NESTED for k in ("both","right","bought_inside","bought_right")]
    core.extend((*WEIGHT,k) for k in ("left","right","bought_left","bought_right"))
    core.extend((a,b,k) for a,b in EXITS for k in ("common","early"))
    core.extend((a,b,k) for a,b in ADDED for k in ("right_day","bought_day"))
    core.extend((p,"G","spare") for p in ACTIVE)
    core.extend((a,b,k) for a,b in CONTROLS.items() for k in ("D_left","D_right"))
    return {(a,b,t,k) for a,b,k in core for t in PARTS}


def decide(books,groups,stats,role):
    control=books["CTRL"][CONTROL]["metrics"]
    rows=stats["rows"]
    require(len(groups)==192 and len(rows)==100 and not groups.duplicated(
            ["center","control","part","group"]).any(),"inventory")
    require(((groups.status=="PASS")==((groups.dates>=20)&(groups.tickers>=5))).all()
            and groups.status.isin(["PASS","INSUFFICIENT"]).all(),"status")
    require(set(zip(groups.center,groups.control,groups.part,groups.group))==mandatory(),"group keys")
    out={}
    for x in CENTERS:
        report={p:score(books[p]["primary"]["metrics"],control,role) for p in (x,"E_"+x)}
        failed=[]
        insufficient=[]
        money={}
        for g in groups.itertuples():
            if contains(x,g.center) and g.status=="INSUFFICIENT":
                insufficient.append("/".join((g.center,g.control,g.part,g.group)))
        for part in PARTS:
            for a,b in PAIRS:
                if contains(x,a):
                    for axis in ("X","K"):
                        key=f"S6-04:{a}~{b}:{part}:{axis}"
                        row=rows[key]
                        require(row["money"]==("PASS" if row["pp"]>0 else "REJECT"),"money")
                        money[key]=row["pp"]>0
            for y in ([x,"W"] if x=="B" else [x]):
                info=stats["match"][y+"_"+part]["all"]
                money["D_"+y+"_"+part]=info["sign"]==1
            for p in (x,"E_"+x):
                key=p+"_"+part
                for mode in ("early","margin"):
                    money[mode+"_"+key]=stats[mode][key]["all"]["sign"]==1
                result=stats["earnings"][key]
                for field in (["positive","clean_positive","X_positive"] if p==x else ["positive","clean_positive"]):
                    money[field+"_"+key]=result[field]==1
        for p,row in report.items():
            failed.extend(p+"/"+k for k,v in row["primary"].items() if not v)
        require(len(money)==(58 if x=="B" else 52),"gate inventory")
        stage="INSUFFICIENT" if insufficient else "CONTINUE" if all(money.values()) and not failed else "REJECT"
        out[x]=dict(books=report,money=money,insufficient=insufficient,failed=failed,stage=stage,
                    all_targets=all(all(e["target"].values()) for e in report.values()),later="NOT_RUN")
    return out
