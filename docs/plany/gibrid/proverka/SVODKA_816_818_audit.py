"""Документальная проверка сводки. Только прежние агрегаты, без прогнозов."""
import csv
import math
import re
from pathlib import Path
from statistics import median

base = Path(__file__).resolve().parents[1]
def rows(name):
    with (base / (name + ".csv")).open() as fp:
        return list(csv.DictReader(fp))

def only(table, **criteria):
    out = [x for x in table if all(x[k] == str(v) for k,v in criteria.items())]
    assert len(out) == 1, criteria
    return out[0]

def doc(name):
    with (base / (name + ".md")).open() as fp:
        return "".join(x for x in fp if "R22" not in x)

def fmt(x, digits=6):
    return f"{float(x):.{digits}f}".replace(".", ",")

report = doc("OTCHET_krugi_816_818")
old = doc("OTCHET_krugi_813_815")
benchmark = doc("SVODKA_588_590")
for line in benchmark.split("Опора H152_P22")[1].split("Исследовательская формула")[0].splitlines():
    if line and line[0:2] != "DM":
        assert line in report, line
sig = rows("g006/significance/r152/summary")
for h in (1,5,22):
    a = only(sig, rule="H152_P22", h=h, period="full")
    b = only(sig, rule="H152_P22", h=h, period="full_bez2022")
    for col,digits in (("p2",5),("holm3",5),("holm9",5),("p2_hln",5),("p_boot",4)):
        assert fmt(a[col],digits) in report
    val = float(b["p2"])
    want = fmt(val,5) if h==22 else f"{val:.2e}".replace(".",",").replace("e-","e−")
    assert want in report, want
assert old.split("Основной счётчик 24147.")[1].split("6198.")[0] in report
assert "215258" in old and "24147" in report
ledger = rows("early_816/ledger")
decision = rows("early_816/decision")
assert len(ledger)==1998 and "217256" in report and 215258+len(ledger)==217256
assert len(decision)==36 and not any(int(x["passed"]) for x in decision)
def rec(y,h,r):
    return only(ledger,block=y,h=h,rule=r)
def delta(y,h,reference,r):
    return float(rec(y,h,reference)["loss"])-float(rec(y,h,r)["loss"])
schedule = report.split("Год    h      XP")[1].split("```")[0]
for y in (2016,2018):
    for h in (1,5,22):
        loss,r = min((float(rec(y,h,r)["loss"]),r) for r in ("P_J","M_J","U_J"))
        phrase = [str(h),fmt(rec(y,h,"XP")["loss"]),fmt(loss),r]
        assert " ".join(phrase) in " ".join(schedule.split())
        print(y,*phrase)
p = delta(2018,22,"T0","P_J")
assert fmt(p,8) in report and fmt(rec(2018,22,"T0")["loss"]) in report
days = [d for d in rows("early_816/days") if (d["block"],d["h"],d["rule"])==("2018","22","P_J")]
march = float(only(days,date="2018-03-07")["own"])
assert abs(math.fsum(float(d["own"]) for d in days)-p)<1e-14 and march>p and fmt(march,8) in report
assert float(rec(2018,22,"P_J")["mae"])>float(rec(2018,22,"XP")["mae"])
assert fmt(-delta(2016,5,"R","M_J"))=="0,000230" and fmt(delta(2016,5,"ZR","ZM_J"))=="0,000147"
assert all(not int(z["toB"])+int(z["toX"]) for z in rows("early_816/switches") if z["rule"]=="ZP_J" and z["block"] in ("2016","2018"))
print("P gain, March 7, rest",p,march,p-march)

panel = rows("early_817/panel")
people = rows("early_817/personal")
assert (len(panel),len(people))==(18,306)
for a in panel:
    group = [z for z in people if all(z[k]==a[k] for k in ("block","h","rule"))]
    assert len(group)==17
    assert median(float(z["shrink0"]) for z in group)==float(a["shrink0"])>.5
    for k in ("toward","n","hit","toB","toX"):
        assert sum(int(z[k]) for z in group)==int(a[k])
    assert abs(float(a["first"])-min((float(z["first"]) for z in group if float(z["first"])>0),default=0))<1e-12
    fresh = math.fsum(float(z["fresh"])*float(z["H0"]) for z in group)/float(a["H0"])
    assert abs(fresh-float(a["fresh"]))<1e-12
a=only(panel,block=2018,h=22,rule="P_J")
assert (a["toward"],a["n"],fmt(a["first"],2),fmt(100*float(a["fresh"]),1))==("1970","3944","7,12","56,7")
print("817",a["toward"],a["n"],a["first"],a["fresh"])

support = rows("early_818/support")
names = rows("early_818/personal")
gates = rows("early_818/gate")
assert (len(support),len(names),len(gates))==(54,918,18)
for a in support:
    group=[z for z in names if all(z[k]==a[k] for k in ("branch","block","h"))]
    assert len(group)==17
    for k in ("n","k0","k1","k2","k2w","eligibleQ","eligibleR","eligibleS","severity","sync"):
        assert abs(math.fsum(float(z[k]) for z in group)-float(a[k]))<1e-9
    assert sum(int(z["var1"])*int(z["var2w"]) for z in group)==int(a["eligibleR"])
for g in gates:
    group=[z for z in support if all(g[k]==z[k] for k in ("branch","h"))]
    wins=sum(int(z[g["channel"]]) for z in group if "Q" in z["block"])
    outer=sum(int(z[g["channel"]]) for z in group if "Q" not in z["block"])
    assert int(g["wins"])==wins and int(g["outer"])==outer
    assert int(g["passed"])==int(outer and wins>=(3 if g["branch"]=="full" else 9))
assert [sum(int(g["passed"]) for g in gates if g["channel"]==c) for c in "QRS"]==[5,0,2]
x=only(support,block=2018,h=22)
assert [int(x[k]) for k in ("k2","d2","k1","k2w","d2w","eligibleR")]==[551,244,28,511,222,7]
share=100*float(x["sync"])/float(x["severity"])
assert round(share)==26
print("818 sync %",share)
assert fmt(.1*(.1-math.log1p(.1)),5)=="0,00047"
assert fmt(.1*(1/1.1-1+math.log1p(.1)),5)=="0,00044"
with (base/"g006/knowledge/MECHANISMS.csv").open() as fp:
    reg=list(csv.DictReader(line for j,line in enumerate(fp) if not j or re.match(r"^[^,]+,81[678],",line)))
assert len(reg)==3
for phrase in ("511 строк на 222 датах","нормированных на меньший прогноз","при нулевом наклоне","Линейное дублирование"):
    assert phrase in report
for n in (816,817,818):
    x=only(reg,rounds=n)
    assert x["audit"]==f"../../proverka/VERDIKT_{n}.md"
    assert (base/"g006/knowledge"/x["formula"]).is_file()
for link in re.findall(r'\]\(([^)]+)\)',report):
    assert (base/link).is_file()
print("PASS")
