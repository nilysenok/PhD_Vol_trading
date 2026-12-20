"""Reproduce the two sets of printed tables from the single signed review journal."""
from pathlib import Path
import hashlib
import json
import re
import sys
from measures import Checks, D, require, PARTS

HERE = Path(__file__).resolve().parent
PIN = "f07e48420b558bfaeedb19f5d673b95d3f0309241d875addef8fa6b8190afe63"
LETTERS = ("A","B","C")
E = ("E_A","E_B","E_C")
JOINT = (("05",LETTERS),("06",LETTERS+E))
OWN = (("04",LETTERS+E),*JOINT)


def read():
    raw = (HERE / "inputs01.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest()==PIN,"review digest")
    lines = list(map(json.loads,raw.splitlines()))
    require([r["event"] for r in lines]==["START","VERIFIED","PASS"] and all(r["calls"]==0 for r in lines),
            "terminal")
    return lines[-1]["studies"]


def number(x):
    if x is None:
        return "—"
    if isinstance(x,D):
        n = round(x,4)
        return ("0,0000" if not n else f"{n:.4f}").replace(".",",").replace("-","−")
    return str(x)


def table(header, rows):
    cols = [k.replace("_"," ") for k in header.split()]
    require(rows and all(len(r)==len(cols) for r in rows),header)
    return "\n".join("| "+" | ".join(map(number,r))+" |" for r in [cols,["---"]*len(cols),*rows])


def fields(row, keys):
    return [D(row[k]) if row[k] is not None else None for k in keys.split()]


def delta(a,b,k):
    return D(a[k])-D(b[k])


def earnings(a,b):
    v = [delta(a,b,k) for k in ("gross","fee","net","rf","xs")]
    return [v[0],-v[1],v[2],-v[3],v[4]]


def ranks(item,pct=5):
    return D(item["ranks"][str(pct)]["K"])


def assignment(d, trials, eq):
    amounts, scaled, goals, parts = [],[],[],[]
    for s,names in (("06",("REF",)),*trials):
        for name in names:
            b = d[s]["books"][name]
            key = "REF" if name=="REF" else s+" "+name
            full = b["R"]
            eq(full["load"],b["goals"]["exposure"])
            for p in PARTS:
                y = b[p]
                require(y["dates"]=={"R":1765,"R1":1008,"R2":757}[p],"calendar")
                row = [key,p,y["n"],*fields(y,"load gross fee net rf xs")]
                parts.append([*row,ranks(b) if p=="R" else D(y["K"])])
            amounts.append([key,full["n"],full["sales"],*fields(full,"freq load gross fee net rf xs")])
            scaled.append([key,*fields(full["bp"],"gross fee net rf xs"),D(full["bp"]["rf"])+D(full["bp"]["fee"])])
            goals.append([key,*fields(b["goals"],"sh year dd days"),
                          *[ranks(b,k) for k in (1,5,10)],b["ranks"]["5"]["removed"]])
    return dict(parts=table("Книга Период Входы Загрузка Валом Комиссия net За_загрузку X K5",parts),
                amounts=table("Книга Входы Выходы Частота Загрузка Валом Комиссия net За_загрузку X",amounts),
                scaled=table("Книга Валом Комиссия net За_загрузку X Порог_X",scaled),
                goals=table("Книга Sharpe Год DD Дни K1 K5 K10 Снято_при_5%",goals))


def differences(d, spec, eq):
    rows = []
    for s,pairs in spec:
        b = d[s]["books"]
        for pair in pairs.split():
            x,y = pair.split("/")
            l,r = b[x],b[y]
            line = earnings(l["R"],r["R"])
            eq(sum(line[:2]),line[2])
            eq(sum(line[2:4]),line[4])
            rows.append([s+" "+pair, *line,ranks(l)-ranks(r)])
    return table("Сравнение Δвал Экономия_комиссии Δnet Экономия_на_загрузке ΔX ΔK5",rows)


def vsref(d,trials,eq):
    dif, part, dates, risks, influence = [],[],[],[],[]
    for s,_ in trials:
        names = LETTERS if s=="05" else E
        b = d[s]["books"]
        for x in names:
            p = d[s]["pairs"][x+"/REF"]
            key = s+" "+x
            dif.append([key,*earnings(b[x]["R"],b["REF"]["R"]),ranks(b[x])-ranks(b["REF"])])
            part.append([key,*fields(p["R1"],"net xs K"),*fields(p["R2"],"net xs K")])
            h = d[s]["effects"][x]
            dates.append([key,*h["year"]["positive"],*h["t"]["positive"],
                         D(h["year"]["best_omitted"]),D(h["t"]["best_omitted"])])
            z = p["split"]
            eq(D(z["same"]["K"])+sum(D(u["K"]) for k,u in z.items() if k!="same"),
               ranks(b[x])-ranks(b["REF"]))
            influence.append([key,z["same"]["n"],z["entry"]["n"],z["exit"]["n"],
                              z["only_a"]["n"],z["only_b"]["n"],D(z["same"]["K"]),
                              D(z["entry"]["K"])+D(z["exit"]["K"]),D(z["only_a"]["K"]),D(z["only_b"]["K"])])
        for x in LETTERS if s=="05" else LETTERS+E:
            y = d[s]["risk"]["REF/"+x]["R"]
            risks.append([s+" "+x,*fields(y,"net_corr"),y["common"],y["common_loss"],y["overlap"],
                          y["overlap_loss"],*fields(y,"overlap_corr"),y.get("dates"),y.get("keys"),y.get("losses")])
    return dict(dif=table("К_REF Δвал Экономия_комиссии Δnet Экономия_на_загрузке ΔX ΔK5",dif),
                parts_ref=table("К_REF Δnet₁ ΔX₁ ΔK₁ Δnet₂ ΔX₂ ΔK₂",part),
                influence=table("К_REF Те_же Вход Выход Свои REF K_те_же K_время K_свои K_REF",influence),
                persistence=table("К_REF Вал_7 net_7 X_7 Вал_17 net_17 X_17 Без_года Без_бумаги",dates),
                risk=table("К_REF ρ Даты Убытки Риск Убытки_при_риске ρ_риск Дат_на_одном_имени Ключи Парные_потери",risks))


def change(d,eq):
    old = d["05"]
    swaps = []
    for x in LETTERS:
        s = old["pairs"][x+"/REF"]["split"]
        require(s["entry"]["n"]==s["exit"]["n"]==0,"evening change")
        a,b = s["only_a"],s["only_b"]
        credit,cost = D(a["left"]),D(b["right"])
        eq(credit-cost,delta(old["books"][x]["R"],old["books"]["REF"]["R"],"net"))
        swaps.append([x,s["same"]["n"],D(s["same"]["left"]),a["n"],credit,1700*credit/a["n"],
                      b["n"],cost,1700*cost/b["n"],credit-cost])
    t = d["06"]
    day, night, limits, names = [],[],[],[]
    for x in E:
        book = t["books"][x]["R"]
        ref = t["books"]["REF"]["R"]
        m = t["morning"][x]
        for p in PARTS:
            v = m[p]
            c = v["cases"]
            require(c["failed_day"]["n"]==c["held_day"]["n"]==0,"unallocated direct loss")
            for k in ("net","xs"):
                eq(v[k],v["daily_"+k])
            day.append([x,p,v["buys"],*fields(v,"unit paid hurdle daily_net net_night daily_xs xs_night"),
                        D(v["daily_xs"])+D(v["xs_night"])])
            night.append([x,p,c["common"]["n"],c["sold_day"]["n"],D(c["sold_day"]["pp"]),
                          c["chain_loss"]["n"],D(c["chain_loss"]["pp"]),
                          c["chain_gain"]["n"],D(c["chain_gain"]["pp"])])
        v = m["R"]
        c = v["cases"]
        z = t["pairs"][x+"/REF"]["split"]
        changed = z["entry"]
        eq(changed["n"],c["sold_day"]["n"])
        eq(changed["right"],-D(c["sold_day"]["pp"]))
        eq(z["only_b"]["n"],c["chain_loss"]["n"])
        eq(z["same"]["n"],c["common"]["n"])
        n = v["buys"]-changed["n"]
        eq(z["only_a"]["n"], n+c["chain_gain"]["n"])
        left,right = D(changed["left"]),D(changed["right"])
        extra = D(v["net"])-left
        chain = D(c["chain_loss"]["pp"])+D(c["chain_gain"]["pp"])
        eq(extra+left-right+chain,delta(book,ref,"net"))
        eq(extra+D(c["chain_gain"]["pp"]),z["only_a"]["left"])
        names.append([x,changed["n"],left,right,left-right,n,extra,extra*1700/n,chain,delta(book,ref,"net")])
        unit = D(v["unit"])
        limits.append([x,D(v["net"])+D(v["fee"]),D(v["fee"]),D(v["net"]),D(v["net_night"]),
                       unit,unit-1700*delta(book,ref,"net")/v["buys"],unit-1700*delta(book,ref,"xs")/v["buys"]])
    return dict(swaps=table("05 Общих net_общих Новых net_новых б.п._новых Убрано net_убранных б.п._убранных Δnet",swaps),
                day=table("06 Период Утро Вал Комиссия Порог_X net_день Δnet_вечер X_день ΔX_вечер ΔX",day),
                night=table("06 Период Общих Продано Δnet Пропуск Δnet_цепь Добавлено net_цепь",night),
                matched=table("06 Замены День Вечер Разность Прочие net_прочих б.п._прочих Цепь Δnet",names),
                limits=table("06 Валом_день Комиссия_день net_день Δnet_вечер Вал_б.п. Нужно_net Нужно_X",limits))


def summary(d):
    eq = Checks()
    joint = dict(**assignment(d,JOINT,eq),**vsref(d,JOINT,eq),**change(d,eq))
    joint["controls"] = differences(d,[("05","A/ALL B/ALL C/ALL A/AF B/BF C/CG"),
                                  ("06","A/AD B/BZ C/CU E_A/E_AD E_B/E_BZ E_C/E_CU")],eq)
    cross = []
    for s,keys in (("05","ALL AF BF CG"),("06","AD BZ CU E_AD E_BZ E_CU")):
        for name in keys.split():
            b = d[s]["books"][name]
            cross.append([s+" "+name,*[y for p in PARTS for y in fields(b[p],"load xs")]])
    joint["cross"] = table("Контроль Загрузка X Загрузка₁ X₁ Загрузка₂ X₂",cross)
    own = dict(**assignment(d,OWN,eq),**vsref(d,OWN,eq))
    own["controls"] = differences(d,[("04","HA/LO HB/HI HC/BOX HB/ZB A/HA B/HB C/HC E_A/E_HA E_B/E_HB E_C/E_HC")],eq)
    rows = []
    for s,books in d.items():
        b = books["books"]
        for k,r in b.items():
            if k=="REF" or D(r["R"]["xs"])<=D(b["REF"]["R"]["xs"]):
                continue
            rows.append([s+" "+k,r["R"]["n"],*fields(r["R"],"load net xs"),ranks(r),
                         *fields(r["goals"],"sh year dd days")])
    own["exception"] = table("Контроль Входы Загрузка net X K5 Sharpe Год DD Дни",rows)
    couple = []
    for s in d:
        for key in ("A/B","A/C","B/C","E_A/E_B","E_A/E_C","E_B/E_C"):
            if key not in d[s]["risk"]:
                continue
            z = d[s]["risk"][key]["R"]
            couple.append([s+" "+key,D(z["net_corr"]),z["common"],z["overlap"],
                           D(z["overlap_corr"]),z["overlap_loss"],z.get("dates")])
    own["couple"] = table("Пара ρ Даты Риск ρ_при_риске Убытки Общая_бумага",couple)
    return {"JOINT06":joint,"REVISION06":own},eq


def verify(text,tables):
    pattern = r"<!-- ([a-z_]+) -->\n((?:\|[^\n]*\|\n)+)"
    groups = re.findall(pattern,text)
    require(groups and len(set(k for k,v in groups))==len(groups),"tags")
    require(sum(len(x.splitlines()) for k,x in groups)==sum(line.startswith("|") for line in text.splitlines()),
            "extra table")
    for k,block in groups:
        require(tables[k]+"\n"==block,k)
    return len(groups), sum(len(x.splitlines())-2 for k,x in groups)


def publish(name, template):
    tables,eq = summary(read())
    body = re.sub(r"^@([a-z_]+)$",lambda m:"<!-- "+m[1]+" -->\n"+tables[name][m[1]],template,flags=re.M)
    print(verify(body,tables[name]),eq.n,eq.error)
    with (HERE.parent/(name+".md")).open("x", encoding="utf-8") as f:
        f.write(body)


if __name__=="__main__":
    for name in sys.argv[1:] or ("JOINT06","REVISION06"):
        require(name in ("JOINT06","REVISION06"),"name")
        if name=="REVISION06":
            from own import blocks
            content,eq = blocks()
        else:
            tables,eq = summary(read())
            content = tables[name]
        raw = (HERE.parent/(name+".md")).read_text()
        print(name,*verify(raw,content),"checks",eq.n,"max",eq.error)
