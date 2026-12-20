"""Numerical tables for the signed receipt, without reopening the peer's summaries."""
from pathlib import Path
import hashlib,json,sys
from math import fsum

P=Path(__file__).resolve().parent
PIN="91033e7257b527600d9053f56988043613949d7b25069f5d2fce547e9dc8b667"
PARTS=("R1","R2")
FIELDS=("gross","fee","net","rf","xs","k")


def number(x):
    return f"{x:.4f}".replace(".",",").replace("-","−") if x else "0"


def table(headers,items):
    def line(values):
        assert len(values)==len(headers)
        return "| "+" | ".join(values)+" |"
    return "\n".join([line(headers),line(["---"]+["---:"]*(len(headers)-1)),*map(line,items)])


def receipt():
    raw=(P/"result01.jsonl").read_bytes()
    assert hashlib.sha256(raw).hexdigest()==PIN
    a,b,r=map(json.loads,raw.splitlines())
    assert a["source"]==json.loads((P/"public504.json").read_bytes())
    assert [a["event"],b["event"],r["event"]]==["START","VERIFIED","SUCCESS"] and b["rows"]==27268
    assert a["calls"]==b["calls"]==r["calls"]==0 and r["numeric"]==21092 and r["peak"]<=1e-12
    assert (r["full"]["supported"],r["excluded"]["supported"])==(98,2000)
    assert r["full"]["disagreements"]==r["excluded"]["disagreements"]==r["graphs"]["changed"]==0
    assert all(not x for x in r["economic"]["moves"].values())
    assert [k for k in r["tests"] if r["tests"][k]["support"]!="SUPPORTED"]==["E_T_R1","T_R1"]
    return r


def select(r):
    rows=[]
    for label in ("T","A","B","B_N","B_acc","C","C_L","C_H","A_T","B_T","C_T"):
        values=[]
        for d in PARTS:
            v=r["tests"][label+"_"+d]
            other=r["tests"]["E_"+label+"_"+d]
            assert dict(v,bps=None)==dict(other,bps=None)
            assert abs(v["bps"]-other["bps"])<6e-14 and number(v["bps"])==number(other["bps"])
            values.extend((number(v["bps"]),"/".join(map(str,v["dates"])),str(min(v["tickers"])),str(v["flips"])))
        rows.append([label,*values])
    return table(["Сравнение","R1, б.п.","Даты","Бумаг","Смен","R2, б.п.","Даты","Бумаг","Смен"],rows)


def contrasts(r):
    raw=r["books"]
    assert sum(len(v["votes"]) for v in raw.values())==58
    assert all(v["failed"]==(["E_REF"] if k.startswith("E_") else []) and not v["day"] for k,v in raw.items())
    def change(a,b,field):
        return 100*fsum(raw[a+"_"+d]["votes"][b][field] for d in PARTS)
    def step(a,b,k):
        if a in ("T","AT"):
            return change("A",b,k)-change("A",a,k)
        return change(a,b,k)
    for k in FIELDS:
        delta=step("T","Q",k)
        for a in "ABC":
            assert abs(change(a,"Q",k)-change(a,"T",k)-delta)<1e-12
    rows=[]
    for a,b in (("T","Q"),("AT","T"),("A","AT"),("B","BI"),("B","BN"),("B","BA"),
                ("C","CX"),("C","CL"),("C","CH"),("A","T"),("B","T"),("C","T"),
                ("E_A","E_REF"),("E_B","E_REF"),("E_C","E_REF")):
        v=[step(a,b,k) for k in FIELDS]
        assert abs(v[0]-v[1]-v[2])<1e-12 and abs(v[2]-v[3]-v[4])<1e-12
        rows.append([a+" / "+b,*map(number,v)])
    return table(["Пара","До платы","Плата","net","Ставка","X","K"],rows)


def actual(r):
    rows=[]
    p=r["portfolios"]
    for a in ("A","B","C","E_REF","E_A","E_B","E_C"):
        q=p[a]
        if a.startswith("E_") and a!="E_REF":
            for k in ("fee","net","trades"):
                assert abs(q[k]-p["E_REF"][k]-p[a[-1]][k])<1e-12
        rows.append([a,str(q["trades"]),number((q["fee"]+q["net"])*100),
                     *[number(q[k]*100) for k in ("fee","net","x","k")]])
    return table(["Книга","Покупки","До платы","Плата","net","X","K"],rows)


if __name__=="__main__":
    r=receipt()
    blocks=[f(r) for f in (select,contrasts,actual)]
    if sys.argv[1:]==["verify"]:
        s=(P/"RESULT.md").read_text()
        assert all(s.count(x)==1 for x in blocks)
        print(len(blocks),sum((len(x.splitlines())-2)*(x.splitlines()[0].count("|")-2) for x in blocks))
    else:
        print("\n\n".join(blocks))
