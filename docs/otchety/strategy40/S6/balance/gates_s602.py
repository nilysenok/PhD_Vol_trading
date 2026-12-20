"""Review each path and require both placements of B."""
import math
from screen_s602 import PAIRS,PARTS,EXTRA,GROUPS,YEARS,mandatory,require
from gates_s6 import score,CONTROL,TARGET

CENTERS=("A","BT","BZ","C")


def decide(books,groups,rows,role):
    control=books["CTRL"][CONTROL]["metrics"]
    require(len(groups)==608 and len(rows)==64,"missing tests")
    index={(x.center,x.control,x.part,x.group):x for x in groups.itertuples()}
    expected={(a,b,p,k) for a,b in PAIRS+EXTRA for p in PARTS for k in GROUPS}
    require(len(index)==len(groups) and set(index)==expected,"duplicate groups")
    require(sum(bool(r.mandatory) for r in index.values())==128,"mandatory controls")
    out={}
    for center in CENTERS:
        report=score(books[center]["primary"]["metrics"],control,role)
        money={}
        bad=[]
        for a,b in PAIRS:
            if a!=center:
                continue
            for part in PARTS:
                for k in sorted(mandatory(a,b)):
                    cell=index[a,b,part,k]
                    ok=cell.dates>=20 and cell.tickers>=5
                    require(cell.mandatory and cell.status==("PASS" if ok else "INSUFFICIENT"),"support")
                    if not ok:
                        bad.append("/".join((b,part,k)))
                for f in ("X","K"):
                    key=f"S6-02:{a}~{b}:{part}:{f}"
                    row=rows[key]
                    require(math.isfinite(row["pp"]) and
                            row["money"]==("PASS" if row["pp"]>0 else "REJECT"),"money")
                    money[key]=row["pp"]>0
        complete=all(money.values()) and all(report["primary"].values())
        status="INSUFFICIENT" if bad else "CONTINUE" if complete else "REJECT"
        # Absolute goals remain separately visible even after an earlier failure.
        out[center]=dict(**report,money=money,insufficient=bad,stage=status,
                         all_targets=all(report["target"].values()),later="NOT_RUN")
    for side in ("BT","BZ"):
        out[side]["joint_B"]=all(out[k]["stage"]=="CONTINUE" for k in ("BT","BZ"))
    return out
