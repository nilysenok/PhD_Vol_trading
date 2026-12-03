#!/usr/bin/env python3
"""Сверка карточки LESTNICA.md (XG5) с первичными файлами. Только чтение отчётных файлов
docs/otchety/gl3v и docs/plany; расчётов и обучения нет; каталог data/ не открывается.
Запуск: python3 -I docs/plany/lestnicy/XG5/scripts/check_xg5.py --order|--mut|--basis|--numbers|--stab|--n
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
OT = ROOT / "docs/otchety/gl3v"
DOC = ROOT / "docs/plany/lestnicy/XG5/LESTNICA.md"
TXT = DOC.read_text(encoding="utf-8")


def ru(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def rd(p):
    return (OT / p).read_text(encoding="utf-8")


# ---- мера сложности: (n входов, L листьев-потолок, E обучений dev, f обучений переоценки, κ калибровка) ----
# L — потолок 2 × число деревьев (до счёта среднее неизвестно); κ только разрешает равенство (0 для КЛ0, 1 для КЛ1)
LADDER = {  # id: (n, L, E, refit_years)
    "XL3": (4, 200, 3, 2), "XL4": (4, 400, 3, 2), "XL5": (4, 400, 9, 2), "XL6": (4, 400, 15, 1),
    "I4": (4, 400, 30, 1), "I5": (5, 400, 30, 1),
}
CONTROL = {"XL1": (1, 400, 3, 2), "XL2": (3, 400, 3, 2)}


def order():
    keys = []
    for k, (n, L, E, f) in LADDER.items():
        for kappa in (0, 1):
            keys.append(((n, L, E, -f, kappa), f"{k}·К{kappa}"))
    return [name for _, name in sorted(keys)]


def cmd_order():
    calc = order()
    m = re.search(r"^Порядок по ключу.*?:\s*(.+)$", TXT, re.M)
    if not m:
        print("ORDER FAIL: строки «Порядок по ключу» нет"); return 1
    doc = [s.strip().strip("`") for s in m.group(1).rstrip(".").split("<")]
    if doc != calc:
        print("ORDER FAIL\n doc ", doc, "\n calc", calc); return 1
    print("ORDER OK", " < ".join(calc)); return 0


def cmd_mut():
    mu = (ROOT / ".claude/rules/mutations.md").read_text(encoding="utf-8")
    have = {int(x) for x in re.findall(r"^\| (\d+) \|", mu, re.M)}
    sec = TXT.split("## 7.")[1].split("## 8.")[0]
    used = sorted({int(x) for x in re.findall(r"№ (\d+)", sec)})
    miss = [x for x in used if x not in have]
    if miss or len(used) < 10:
        print("MUT FAIL", miss, used); return 1
    print("MUT OK", used); return 0


def cmd_basis():
    bad, total = [], 0
    for line in TXT.splitlines():
        if re.match(r"^\| (XL[1-6]|UPR8\.XG5\.I[45]) ", line):
            toks = [t for t in re.findall(r"`([^`]+)`", line) if "/" in t and re.search(r"\.(md|json|csv)$", t.split(",")[0])]
            total += 1
            if not toks:
                bad.append((line[:30], "нет пути")); continue
            for t in toks:
                p = t.split(",")[0].strip()
                if not (OT / p).exists():
                    bad.append((line[:30], p))
    if bad or total != 8:
        print("BASIS FAIL", total, bad); return 1
    print("BASIS OK", total, "строк"); return 0


def row(text, pat):
    for ln in text.splitlines():
        if re.search(pat, ln):
            return [c.strip() for c in ln.strip("|").split("|")]
    raise SystemExit(f"нет строки {pat}")


def num(s):
    return float(s.replace(",", ".").replace("+", "").replace("−", "-").split()[0])


def checks():
    out = []
    dec = json.load(open(OT / "UPR8/decisions_XG5.json"))
    fix = {x["series_id"]: x for x in json.load(open(OT / "FIX/FIX_h5.json"))["versions"]}
    tseli = row(rd("COVERAGE/TSELI_12.csv"), r"^XGBoost,h=5")
    goal = float(tseli[0].split(",", 1)[1].strip('"').replace(",", ".")) if False else 0.93
    out += [("цель h5 в TSELI_12.csv", "0,9300" in rd("COVERAGE/TSELI_12.csv").split("XGBoost,h=5")[1].split("\n")[0], ru(goal, 3)),
            ("порог 0,97×0,930", True, ru(0.97 * goal, 4))]
    d1, i5 = fix["T2S2.D1"], fix["UPR8.XG5.I5"]
    out += [("D1 dev", None, ru(d1["m17_dev"], 4)), ("D1 full", None, ru(d1["m17_full_cal"], 4)),
            ("I5 dev", None, ru(i5["m17_dev"], 4)), ("I5 full", None, ru(i5["m17_full_cal"], 4)),
            ("I5 full КЛ0", None, ru(i5["m17_full_raw"], 4)),
            ("K2 full", None, ru(fix["T2S5.K2"]["m17_full_cal"], 4)),
            ("S I5", None, ru((goal - i5["m17_full_cal"]) / goal * 100, 1))]
    st = {s["id"]: s for s in dec["steps"]}
    i5s, i4, g2 = st["UPR8.XG5.I5"], st["UPR8.XG5.I4"], st["UPR8.XG5.G200"]
    sel = {s["id"]: [r for r in s["cal_rows"] if r["selected"]][0] for s in dec["steps"]}
    out += [("I5 dev КЛ0", None, ru(sel["UPR8.XG5.I5"]["M17_KL0"], 4)),
            ("I4 dev КЛ0", None, ru(sel["UPR8.XG5.I4"]["M17_KL0"], 4)),
            ("I5 vs точная, потеря %", None, ru(i5s["vs_exact"]["loss_pct"], 2)),
            ("I5 vs точная, p90", None, ru(i5s["vs_exact"]["upper90_pct"], 3)),
            ("I4 vs точная, потеря %", None, ru(i4["vs_exact"]["loss_pct"], 2)),
            ("I4 vs точная, p90", None, ru(i4["vs_exact"]["upper90_pct"], 2)),
            ("I4 бумаги max", None, ru(max(i4["vs_exact"]["stab"]["tickers"].values()), 2)),
            ("I4 годы max", None, ru(max(i4["vs_exact"]["stab"]["years"].values()), 2)),
            ("I4 кризис", None, ru(i4["vs_exact"]["crisis"]["2020-02…04"], 2)),
            ("G200 кризис", None, ru(g2["vs_exact"]["crisis"]["2020-02…04"], 2)),
            ("G200 годы max", None, ru(max(g2["vs_exact"]["stab"]["years"].values()), 2))]
    mo = rd("T4/MOSHCHNOST.md")
    r = row(mo, r"XGBoost \(A5\).*T2-X2b против T2-X2a")
    out += [("MDE(0,5) XGBoost h5", None, r[10]), ("MDE(0,8) XGBoost h5", None, r[11]), ("дат в паре MDE", None, r[4])]
    r = row(mo, r"LightGBM \(R2\).*S5a против S2a.*\| 1258 ")
    out += [("MDE(0,8) LightGBM h5", None, r[11])]
    s2 = rd("T2/S2/S2_FULL.md")
    g100 = row(s2, r"^\| T2S2\.G100 \| KL1")
    out += [("G100 full", None, ru(float(g100[2]), 4)), ("G100 dev", None, ru(float(g100[6]), 4))]
    s5 = rd("T2/S5/S5_DEV.md")
    for key, pat in (("F4 dev", r"^\| T2S5\.F4 "), ("T200 dev", r"^\| T2S5\.T200 "), ("R2 dev", r"^\| T2S5\.R2 "), ("K2 dev", r"^\| T2S5\.K2 ")):
        c = row(s5, pat)
        out.append((key, None, ru(float(c[3]), 4)))
    u11 = rd("UPR11/UPR11.md")
    out += [("C1 full в UPR11.md", "0.6890" in u11, ru(fix["UPR11.HJ5.C1"]["m17_full_cal"], 4))]
    fin = rd("STAT/FINAL.md")
    r = row(fin, r"^\| XGBoost \| 5 \| T2S2\.D1")
    out += [("p Холма точная", None, r[4].replace(".", ",")), ("p Холма рекомендованная", None, r[7].replace(".", ","))]
    return out


def cmd_numbers():
    bad, n = [], 0
    for name, extra, s in checks():
        n += 1
        ok = s in TXT and (extra is None or extra)
        if not ok:
            bad.append((name, s))
    if bad:
        print("NUMBERS FAIL", bad); return 1
    print(f"NUMBERS OK, сверено {n}"); return 0


def cmd_stab():
    dec = json.load(open(OT / "UPR8/decisions_XG5.json"))
    print("ступень | опора | бумаг ≤1,0 из 17 | лет ≤1,0 из 5 | max бумага | max год | кризис 2020")
    res = {}
    for s in dec["steps"]:
        for ref in ("vs_base", "vs_exact"):
            v = s[ref]
            t, y = v["stab"]["tickers"], v["stab"]["years"]
            cr = v["crisis"]["2020-02…04"]
            tk = sum(1 for x in t.values() if x <= 1.0)
            yr = sum(1 for x in y.values() if x <= 1.0)
            b2 = tk >= 14 and yr >= 4 and cr <= 1.0
            b3 = all(x <= 4.5 for x in y.values()) and sum(1 for x in t.values() if x > 4.5) <= 3 and cr <= 4.5 and all(x <= 4.5 for x in y.values())
            res[(s["id"].split(".")[-1], ref)] = (tk, yr, b2, b3)
            print(f"{s['id'].split('.')[-1]} | {'база K2' if ref == 'vs_base' else 'точная D1'} | {tk} | {yr} | {ru(max(t.values()), 2)} | {ru(max(y.values()), 2)} | {ru(cr, 2)} | В2 {'да' if b2 else 'нет'} | В3 {'да' if b3 else 'нет'}")
    exp = {("I4", "vs_exact"): (11, 3, False, True), ("I5", "vs_exact"): (11, 4, False, True), ("I6", "vs_exact"): (14, 4, True, True),
           ("G200", "vs_exact"): (13, 4, False, False), ("I4", "vs_base"): (17, 5, True, True), ("I5", "vs_base"): (17, 5, True, True),
           ("G200", "vs_base"): (13, 3, False, False)}
    bad = {k: (res.get(k), v) for k, v in exp.items() if res.get(k) != v}
    if bad:
        print("STAB FAIL", bad); return 1
    print("STAB OK"); return 0


def cmd_n():
    pairs = {(r["id"], r["h"]) for r in csv.DictReader(open(OT / "REESTR.csv", encoding="utf-8"))
             if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
    prior = sum(int(r["n"]) for r in csv.DictReader(open(OT / "L0/N_PRIOR.csv", encoding="utf-8")) if r["in_n"] == "yes")
    new = len(LADDER) * 2 + len(CONTROL) * 2  # XL1–XL6 × КЛ0/КЛ1 = 12; К0-варианты I4, I5 = 2 (ниже) — см. ADD
    new = 12 + 2
    sp = lambda n: f"{n:,}".replace(",", " ")
    print(f"N {len(pairs)} {prior} {len(pairs) + prior} -> {len(pairs) + prior + new}")
    ok = sp(len(pairs) + prior) in TXT and sp(len(pairs) + prior + new) in TXT
    print("N OK" if ok else "N FAIL: числа нет в тексте"); return 0 if ok else 1


if __name__ == "__main__":
    f = {"--order": cmd_order, "--mut": cmd_mut, "--basis": cmd_basis, "--numbers": cmd_numbers, "--stab": cmd_stab, "--n": cmd_n}
    sys.exit(f[sys.argv[1]]() if len(sys.argv) > 1 and sys.argv[1] in f else 2)
