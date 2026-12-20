"""Second D-199 trio, from the S6 review receipts and released S6 summary only."""
from decimal import Decimal as D
from hashlib import sha256
from pathlib import Path
import csv
import io
import json
import sys

HERE=Path(__file__).resolve().parent
SIX=HERE.parent
PINS={
    "peer502/review09.jsonl":"e2e084de1f27d0b1e1f83a0d09bf46e6bd5ae943d2b427efa9e1bdcb5fe8353c",
    "peer503/result01.jsonl":"cd80273cd0a653a6c1f18914b24019b85403ed323270d38c128dd07501627d2b",
    "study03/three.csv":"c5d0a4df0c4749d9f273d655c0776f2552f795f29be75f10d1e617a9d23fe773",
    "study03/tables/matched.csv":"448c2469a0270ad5e13344cab606f924887ca8e5f6ac49b0e0a85df869a59c27",
}
PARTS=("R1","R2")


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def get(k):
    raw=(SIX/k).read_bytes()
    require(sha256(raw).hexdigest()==PINS[k], "source "+k)
    if k.endswith(".csv"):
        return list(csv.DictReader(io.StringIO(raw.decode())))
    start,end=[json.loads(line,parse_float=D) for line in raw.splitlines()]
    require(start["event"]=="START" and end["event"]=="SUCCESS" and start["calls"]==end["calls"]==0,"receipt")
    return end


def money(gross,saved,net):
    require(abs(gross+saved-net)<D("1e-10"), "gross minus commission")
    return {"gross":gross, "saved":saved, "net":net}


def make_rows():
    early=get("peer502/review09.jsonl")["effects"]
    latest=get("peer503/result01.jsonl")
    six={v["name"]:v for v in get("study03/three.csv")}
    matches={(q["center"],q["part"]):q for q in get("study03/tables/matched.csv") if q["exclusion"]=="all"}
    require(len(six)==28 and len(matches)==6,"S6 records")
    answer=[]
    def add(episode,k,key,cash,evening,x,w5,parts):
        row={"episode":episode,"center":k,"control":key,**cash}
        for part,(bps,dates,tickers) in zip(PARTS,parts):
            row.update({part+"_bps":bps,part+"_dates":dates,part+"_tickers":tickers,
                        part+"_enough":dates>=20 and tickers>=5})
        row.update({"evening_"+col:v for col,v in evening.items()})
        row.update(evening_x=x,evening_k=w5)
        answer.append(row)
    for k,control in zip("ABC",("AQ","BU","CW")):
        d=early[k]
        g,n=d["evening_gross_pp"],d["evening_pp"]
        add("S502",k,control,money(d["gross_pp"],d["saved_pp"],d["delta_pp"]),
            money(g,n-g,n),d["evening_x_pp"],d["evening_k_pp"],
            [(d[r]["bps"],d[r]["min_days"],d[r]["min_papers"]) for r in PARTS])
    for k,control in zip("ABC",("EARLY","UPPER","BASE")):
        a="03-"+k
        def delta(b,col):
            return D(six[a][col])-D(six[b][col])
        def flow(b):
            return money(delta(b,"gross"),-delta(b,"fee"),delta(b,"net"))
        parts=[]
        for r in PARTS:
            z=matches[k,r]
            parts.append((D(z["D"]),min(int(z[x+"_dates"]) for x in ("left","right")),
                           min(int(z[x+"_papers"]) for x in ("left","right"))))
        add("S603",k,control,flow("03-"+control),flow("REF"),delta("REF","excess"),delta("REF","k"),parts)
    for k in "ABC":
        def sums(a,b):
            d=[latest["money"][a+"_"+r][b] for r in PARTS]
            return {field:sum(q[field] for q in d) for field in ("gross","saved","net","k","x")}
        def flow(v):
            return money(v["gross"],v["saved"],v["net"])
        joined=sums("E_"+k,"E_REF")
        parts=[]
        for r in PARTS:
            z=latest["support"][k+"_"+r]
            parts.append((z["bps"],min(z["days"]),min(z["papers"])))
        add("S503",k,k+"P",flow(sums(k,k+"P")),flow(joined),joined["x"],joined["k"],parts)
    return answer


def generate():
    data=make_rows()
    s=io.StringIO()
    writer=csv.DictWriter(s,fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    writer.writerows(data)
    return s.getvalue().encode()


if __name__=="__main__":
    path=HERE/"cross.csv"
    raw=generate()
    if sys.argv[1:]==["create"]:
        with path.open("xb") as f:
            require(f.write(raw)==len(raw),"short write")
    else:
        require(sys.argv[1:]==["verify"],"operation")
    require(path.read_bytes()==raw,"aggregate file")
    print("PASS",sha256(raw).hexdigest())
