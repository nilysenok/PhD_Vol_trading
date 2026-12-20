"""C6-01 v2. Decisions from closed role publications, never used for trading."""
import math
from screen01 import PAIRS,PARTS,YEARS,required,require

CENTERS=("A","B","C")
TARGET={"sharpe_ew":2.06,"dohodnost_pct":3.7,"prosadka_pct":-4.7,"dolya_pribylnyh_dnej_pct":61.4}
CONTROL="normalized_cut_fullraw"


def score(m,control,role):
    from c118_summary import primary_screen
    y=m["years"]
    require(set(y)==set(map(str,YEARS)),"annual keys")
    require(all(type(v) in (float,int) and not math.isinf(v) for v in y.values()),"annual value")
    for x in [*[m[k] for k in (*TARGET,"mera","without_best5")],control["mera"],control["prosadka_pct"]]:
        require(type(x) in (float,int) and math.isfinite(x),"metric")
    if role=="author":
        primary=primary_screen(m,control,"S6")
        target={k:m[k]>=v for k,v in TARGET.items()}
    else:
        require(role=="independent","role")
        primary=dict(sharpe=not m["sharpe_ew"]<1.5,
                     years=not any(not math.isfinite(v) or v<=0 for v in y.values()),
                     measure=not m["mera"]>control["mera"],
                     drawdown=not m["prosadka_pct"]<control["prosadka_pct"],
                     without_best5=not m["without_best5"]<1.)
        target=dict(sharpe_ew=not m["sharpe_ew"]<2.06,dohodnost_pct=not m["dohodnost_pct"]<3.7,
                    prosadka_pct=not m["prosadka_pct"]< -4.7,
                    dolya_pribylnyh_dnej_pct=not m["dolya_pribylnyh_dnej_pct"]<61.4)
    require(all(type(v) is bool for v in (*primary.values(),*target.values())),"gate type")
    return dict(primary=primary,target=target,undefined=sorted(k for k,v in y.items() if not math.isfinite(v)))


def decide(books,groups,rows,role):
    control=books["CTRL"][CONTROL]["metrics"]
    require(len(groups)==162 and len(rows)==36,"missing tests")
    index={(x.center,x.control,x.part,x.group):x for x in groups.itertuples()}
    require(len(index)==len(groups),"duplicate groups")
    out={}
    for center in CENTERS:
        report=score(books[center]["primary"]["metrics"],control,role)
        money={}
        bad=[]
        for a,b in PAIRS:
            if a!=center:
                continue
            for part in PARTS:
                for k in sorted(required(b)):
                    cell=index[a,b,part,k]
                    ok=cell.dates>=20 and cell.tickers>=5
                    require(cell.mandatory and cell.status==("PASS" if ok else "INSUFFICIENT"),"support")
                    if not ok:
                        bad.append("/".join((b,part,k)))
                for f in ("X","K"):
                    key=f"S6-01:{a}~{b}:{part}:{f}"
                    row=rows[key]
                    require(math.isfinite(row["pp"]) and
                            row["money"]==("PASS" if row["pp"]>0 else "REJECT"),"money")
                    money[key]=row["pp"]>0
        complete=all(money.values()) and all(report["primary"].values())
        status="INSUFFICIENT" if bad else "CONTINUE" if complete else "REJECT"
        # Absolute goals remain separately visible even after an earlier failure.
        out[center]=dict(**report,money=money,insufficient=bad,stage=status,
                         all_targets=all(report["target"].values()),later="NOT_RUN")
    return out
