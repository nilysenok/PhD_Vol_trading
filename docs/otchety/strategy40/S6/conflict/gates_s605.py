"""Support, 100 economic checks and the five primary conditions."""
import math
from screen_s605 import PAIRS,PARTS,EXTRA,GROUPS,YEARS,mandatory,require,MATCHES
from gates_s6 import score,CONTROL,TARGET

CENTERS=("A","B","C")


def needed():
    groups={(a,b,p,k):k in mandatory(a,b) for a,b in PAIRS+EXTRA for p in PARTS for k in GROUPS}
    for p in PARTS:
        for a in CENTERS:
            for k in ("buy_minus","buy_plus","right_minus","right_plus"):
                groups[a,"orientation",p,k]=True
        for a,b in MATCHES:
            for k in ("D_left","D_right"):
                groups[a,b,p,k]=a!="CG"
    return groups


def decide(books,groups,rows,role,matched,absolute):
    control=books["CTRL"][CONTROL]["metrics"]
    require(len(groups)==948 and len(rows)==76 and len(matched)==14 and len(absolute)==12,"missing tests")
    index={(x.center,x.control,x.part,x.group):x for x in groups.itertuples()}
    require(len(index)==len(groups) and {k:v.mandatory for k,v in index.items()}==needed(),"groups")
    require(sum(bool(r.mandatory) for r in index.values())==200,"mandatory controls")
    for x in index.values():
        ok=x.dates>=20 and x.tickers>=5
        require(x.keys>=max(x.dates,x.tickers) and x.status==("PASS" if ok else "INSUFFICIENT"),"support")
    out={}
    for center,expected in zip(CENTERS,(32,26,42)):
        report=score(books[center]["primary"]["metrics"],control,role)
        money={}
        bad=["/".join((b,p,k)) for (a,b,p,k),r in index.items() if a==center and r.mandatory and r.status!="PASS"]
        for a,b in PAIRS:
            if a!=center:
                continue
            for part in PARTS:
                for f in ("X","K"):
                    key=f"S6-05:{a}~{b}:{part}:{f}"
                    row=rows[key]
                    require(math.isfinite(row["pp"]) and
                            row["money"]==("PASS" if row["pp"]>0 else "REJECT"),"money")
                    money[key]=row["pp"]>0
                if (a,b) in MATCHES:
                    item=matched[a+"_"+b+"_"+part]["all"]
                    for side in ("left","right"):
                        q=item[side]
                        r=index[a,b,part,"D_"+side]
                        require((q["enough"],q["buys"],q["dates"],q["papers"])==
                                (r.status=="PASS",r.keys,r.dates,r.tickers),"match coverage")
                    require((item["sign"] is None)==(item["weight"]==0),"missing match")
                    money[a+"~"+b+":"+part+":D"]=None if item["sign"] is None else item["sign"]==1
        for part in PARTS:
            for f in ("net","X"):
                key=center+":"+part+":"+f
                require(math.isfinite(absolute[key]),"absolute")
                money[key]=absolute[key]>0
        require(len(money)==expected,"requirements")
        complete=all(money.values()) and all(report["primary"].values())
        status="INSUFFICIENT" if bad else "CONTINUE" if complete else "REJECT"
        out[center]=dict(**report,money=money,insufficient=bad,stage=status,
                         all_targets=all(report["target"].values()),later="NOT_RUN")
    return out
