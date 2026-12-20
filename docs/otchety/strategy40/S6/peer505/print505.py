"""Reproduce the numerical tables solely from the successful peer receipt."""
from pathlib import Path
import json
from hashlib import sha256

HERE=Path(__file__).parent
PIN="864e4a6398e9addea46f96049de9dacefda44f70f8838af8b1336df66a245025"


def fmt(x,n=4):
    return f"{x:.{n}f}".replace(".","," ).replace("-","−")


def render(result):
    tests=result["support"]["tests"]
    def table(headers,rows):
        def row(cols):
            assert len(cols)==len(headers)
            return "| "+" | ".join(map(str,cols))+" |"
        return "\n".join([row(headers),row(["---"]+["---:"]*(len(headers)-1)),*map(row,rows)])
    def estimates():
        for label in "A A_O B B_O C_M C_L C_RX C_RY C_DX C_DY".split():
            item=[label]
            for part in ("R1","R2"):
                q=tests[label+"_"+part]
                peer=tests["E_"+label+"_"+part]
                assert all(q[k]==peer[k] for k in q if k!="bps")
                assert max((abs(a-b) for a,b in zip(q["bps"],peer["bps"])),default=0)<1e-10
                item.extend([fmt(q["bps"][0]) if q["bps"] else "нет",
                            "/".join(str(int(v)) for v in q["dates"]),q["lost"],q["flips"]])
            yield item
    yield table(["Условие","R1, б.п.","Даты","Недобор","Смена","R2, б.п.","Даты","Недобор","Смена"],estimates())
    def retries():
        for b in "ABC":
            for j,state in enumerate(dict(A="X",B="Y",C="XY")[b]):
                row=[b+" "+state]
                for part in ("R1","R2"):
                    s=result["books"][b+"_"+part]["states"][j]
                    row.extend([s["n"],s["dates"],s["stocks"],fmt(s["unit"]+s["hurdle"]),fmt(s["unit"])])
                yield row
    yield table(["Повтор","R1, шт.","Даты","Бумаг","До платы","После","R2, шт.","Даты","Бумаг","До платы","После"],retries())
    def score():
        for book in ("A","B","C","E_A","E_B","E_C","E_REF"):
            s=result["portfolios"][book]
            row=[book,s["trades"],fmt(100*(s["net"]+s["fee"]))]
            row.extend(fmt(100*s[k]) for k in ("fee","net","funding","x","k"))
            row.append(sum(s["gate_"+key] for key in ("dd","measure","positive","sh","w5")))
            yield row
    yield table(["Книга","Покупки","До платы","Плата","net","Списание","X","K","Из 5"],score())
    def change():
        for b in ("C","E_C"):
            for p in ("R1","R2","R"):
                q=result["concentration"]["rows"][b][p]
                assert q["signs"][0]==q["signs"][1]
                row=[b,p,int(q["stock"]["buy"])]
                row.extend(fmt(1e4*q["stock"][k],8) for k in ("gross","fee","net","rf","xs"))
                row.append(fmt(1e4*q["clock"]["xs"],8))
                yield row
    yield table(["Книга","Часть","Входы","До платы","Плата","net","Списание","X по бумагам","X по частям"],change())


def verify():
    raw=(HERE/"result02.jsonl").read_bytes()
    assert sha256(raw).hexdigest()==PIN
    result=json.loads(raw.splitlines()[-1])
    blocks=list(render(result))
    doc=(HERE/"RESULT.md").read_text()
    assert all(doc.count(v)==1 for v in blocks)
    print("verified",len(blocks),"tables",PIN)


if __name__=="__main__":
    verify()
