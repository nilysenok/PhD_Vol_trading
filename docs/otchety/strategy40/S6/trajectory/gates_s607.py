"""Validate the exact inventory before scoring the combined policies."""
from coverage_s607 import CENTERS,MAIN,PAIRS,MATCHES,PARTS,ACTIVE,ADDED,require
from gates_s6 import score,CONTROL


def mandatory():
    rows=[(a,b,k) for a,b in MAIN for k in ("both","right","bought_inside","bought_right")]
    rows.extend((a,b,"added") for a,b in ADDED)
    rows.extend((a,"TIME","prompt") for a in ACTIVE)
    rows.extend((a,b,"D_"+s) for a,b in MATCHES for s in ("left","right"))
    return {(a,b,t,k) for a,b,k in rows for t in PARTS}


def decide(books,groups,stats,role):
    control=books["CTRL"][CONTROL]["metrics"]
    rows=stats["rows"]
    keys=["center","control","part","group"]
    require(len(groups)==242 and len(rows)==100 and not groups.duplicated(keys).any(),"inventory")
    require(((groups.status=="PASS")==((groups.dates>=20)&(groups.tickers>=5))).all()
            and groups.status.isin(["PASS","INSUFFICIENT"]).all(),"status")
    require(set(groups[keys].itertuples(index=False,name=None))==mandatory(),"group keys")
    out={}
    for x in CENTERS:
        report={p:score(books[p]["primary"]["metrics"],control,role) for p in (x,"E_"+x)}
        insufficient=[]
        unstable=[]
        money={}
        for g in groups.itertuples():
            if g.center[-1]==x and g.status=="INSUFFICIENT":
                insufficient.append("/".join((g.center,g.control,g.part,g.group)))
        for part in PARTS:
            for a,b in PAIRS:
                if a[-1]!=x:
                    continue
                for axis in ("X","K"):
                    key=f"S6-07:{a}~{b}:{part}:{axis}"
                    row=rows[key]
                    require(row["money"]==("PASS" if row["pp"]>0 else "REJECT"),"money")
                    money[key]=row["pp"]>0
                if (a,b) in MATCHES:
                    index=f"{a}~{b}:{part}"
                    for tag in ("move","net"):
                        info=stats["match"][index]["all"][tag]
                        label="D_"+tag+":"+index
                        if info["stable"] is False:
                            unstable.append(label)
                        money[label]=None if info["sign"] is None else info["sign"]==1
            for p in (x,"E_"+x):
                key=p+":"+part
                values=stats["earnings"][key]
                expected={"day_net","day_X","prompt_net","prompt_X"}
                if p!=x:
                    expected.add("vs_REF")
                require(set(values)==expected,"earnings keys")
                for tag,v in values.items():
                    money[key+":"+tag]=v>0
        failed=[k for k,v in report["E_"+x]["primary"].items() if not v]
        require(len(money)==(78 if x=="A" else 62),"gate count")
        ok=all(money.values()) and not failed and not unstable
        stage="INSUFFICIENT" if insufficient else "CONTINUE" if ok else "REJECT"
        out[x]=dict(books=report,money=money,insufficient=insufficient,failed=failed,unstable=unstable,
                    stage=stage,all_targets=all(report["E_"+x]["target"].values()),later="NOT_RUN")
    return out
