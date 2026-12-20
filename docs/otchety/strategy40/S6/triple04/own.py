"""Descriptive comparisons for S6-04 through S6-06, fixed exposures, no new trades."""
from print_review import D, LETTERS, E, PARTS, HERE, delta, read, ranks, require, summary, table, verify
import re


def efficiency(book,p):
    x = book[p]
    require(D(x["load"])>0,"empty exposure")
    return D(x["xs"])/D(x["load"])


def better(book,ref,p):
    cross = D(book[p]["xs"])*D(ref[p]["load"])-D(ref[p]["xs"])*D(book[p]["load"])
    require((cross>0)==(efficiency(book,p)>efficiency(ref,p)),"ratio")
    return cross>0


def additional(d,eq):
    winners,overview,sales,robust,balanced,corner = [],[],[],[],[],[]
    for s,study in d.items():
        b = study["books"]
        ref = b["REF"]
        alt = {k:v for k,v in b.items() if k!="REF"}
        for k,r in alt.items():
            eq(r["R"]["load"],r["goals"]["exposure"])
            for p in PARTS:
                if better(r,ref,p):
                    winners.append((s,k,p))
            if D(r["R"]["xs"])>D(ref["R"]["xs"]):
                corner.append([s+" "+k,D(r["R1"]["xs"]),D(r["R2"]["xs"]),efficiency(r,"R"),
                               ranks(r,1),D(r["R1"]["K"]),D(r["R2"]["K"]),ranks(r),ranks(r,10)])
        leaders = []
        for p in PARTS:
            value,key = max((efficiency(r,p),key) for key,r in alt.items())
            leaders.extend([key,value,efficiency(ref,p)])
        overview.append([s,len(alt),*leaders])
        counts = [sum(D(r["R"][f])>D(ref["R"][f]) for r in alt.values()) for f in ("net","xs")]
        kings = [sum(ranks(r,q)>ranks(ref,q) for r in alt.values()) for q in (1,5,10)]
        target = [sum(D(r["goals"][k])>=D(v) for r in alt.values())
                  for k,v in (("sh","2.06"),("year","3.70"),("dd","-4.70"),("days","61.4"))]
        robust.append([s,len(alt),*counts,*kings,sum(ranks(r)>0 for r in alt.values()),*target])
        for x in LETTERS if s=="05" else E:
            a = b[x]
            for p in PARTS:
                k = ranks(a)-ranks(ref) if p=="R" else delta(a[p],ref[p],"K")
                balanced.append([s+" "+x,p,a[p]["n"],D(a[p]["load"]),delta(a[p],ref[p],"gross"),
                                 delta(ref[p],a[p],"fee"),delta(a[p],ref[p],"net"),
                                 delta(a[p],ref[p],"xs"),k,efficiency(a,p)])
        if s=="04":
            for prefix in ("","E_"):
                for key in LETTERS:
                    x,y = prefix+key,prefix+"H"+key
                    pair = study["pairs"][x+"/"+y]
                    pieces = pair["split"]
                    eq(sum(pieces[k]["n"] for k in ("entry","only_a","only_b")),0)
                    q = pieces["exit"]
                    n = q["n"]
                    net = D(q["left"])-D(q["right"])
                    eq(net,delta(b[x]["R"],b[y]["R"],"net"))
                    need = delta(ref["R"],b[y]["R"],"net") if prefix else -D(b[y]["R"]["net"])
                    sales.append([x+"/"+y,pieces["same"]["n"],n,D(pair["R1"]["net"]),
                                  D(pair["R2"]["net"]),net,net*1700/n,need*1700/n])
    require(not winners,"efficiency interpretation")
    return dict(exit=table("04 Те_же Продажи Δnet₁ Δnet₂ Δnet Выигрыш Нужно",sales),
                coverage=table("Опыт Всего net X K1 K5 K10 K5>0 Sharpe Год DD Дни",robust),
                peak=table("Опыт Всего Лидер_R X/загрузка REF Лидер₁ X/загрузка₁ REF₁ Лидер₂ X/загрузка₂ REF₂",overview),
                details=table("Контроль X₁ X₂ X/загрузка K1 K5₁ K5₂ K5 K10",corner),
                totals=table("Книга Период Входы Загрузка Δвал Экономия Δnet ΔX ΔK5 X/загрузка",balanced))


def blocks():
    d=read()
    elem,eq=summary(d)
    f=elem["REVISION06"]
    f.update(additional(d,eq))
    return f,eq


def prepare(template):
    f,eq = blocks()
    body = re.sub(r"^@([a-z_]+)$",lambda m:"<!-- "+m[1]+" -->\n"+f[m[1]],template,flags=re.M)
    print(verify(body,f),eq.n,eq.error)
    with (HERE.parent/"REVISION06.md").open("x", encoding="utf-8") as dst:
        dst.write(body)


if __name__=="__main__":
    f,eq = blocks()
    print("REVISION06",*verify((HERE.parent/"REVISION06.md").read_text(),f),"checks",eq.n,"max",eq.error)
