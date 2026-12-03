#!/usr/bin/env python3
"""Сверка карточки LESTNICA.md (XG5) с первичными файлами. Только чтение отчётных файлов
docs/otchety/gl3v, docs/plany и .claude/rules/mutations.md; расчётов и обучения нет; data/ не открывается.
Запуск: python3 -I docs/plany/lestnicy/XG5/scripts/check_xg5.py --order|--mut|--basis|--numbers|--stab|--n|--cons|--spec
Источники: таблица ступеней и таблицы потерь берутся из текста карточки и сверяются с файлами;
ожидаемых значений в виде констант в скрипте нет, кроме формулировок вердиктов В2/В3 (они проверяются, а не источник).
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
BODY = TXT.split("\n## 0. ", 1)[1]  # без раздела «Изменения после проверки» (там цитируются прежние формулировки)


def ru(x, nd):
    return f"{x:.{nd}f}".replace(".", ",")


def rd(p):
    return (OT / p).read_text(encoding="utf-8")


def dec():
    return json.load(open(OT / "UPR8/decisions_XG5.json"))


def fixv():
    return {x["series_id"]: x for x in json.load(open(OT / "FIX/FIX_h5.json"))["versions"]}


def goal():
    for r in csv.reader(rd("COVERAGE/TSELI_12.csv").splitlines()):
        if r[:2] == ["XGBoost", "h=5"]:
            return float(r[2].replace(",", "."))
    raise SystemExit("нет строки XGBoost,h=5 в TSELI_12.csv")


# ---- таблица ступеней карточки -> (n, L, E, период, зёрна) ----
def ladder_rows():
    rows = {}
    for ln in TXT.splitlines():
        if re.match(r"^\| (XL[1-6]|UPR8\.XG5\.I[45]) \|", ln):
            c = [x.strip() for x in ln.strip().strip("|").split("|")]
            first = lambda s: int(re.search(r"\d+", s).group())
            rows[c[0]] = dict(n=first(c[1]), L=first(c[3]), seeds=first(c[4]), refit=2 if "2 года" in c[5] else 1,
                              E=first(c[6]), control="контроль" in c[9], inputs=c[1], row=ln)
    return rows


def order_from_table():
    keys = []
    for k, r in ladder_rows().items():
        if r["control"]:
            continue
        for kappa in (0, 1):
            keys.append(((r["n"], r["L"], r["E"], -r["refit"], kappa), f"{k.replace('UPR8.XG5.', '')}·К{kappa}"))
    return [name for _, name in sorted(keys)]


def cmd_order():
    calc = order_from_table()
    m = re.search(r"^Порядок по ключу.*?:\s*(.+)$", TXT, re.M)
    if not m:
        print("ORDER FAIL: строки «Порядок по ключу» нет"); return 1
    doc = [s.strip().strip("`") for s in m.group(1).rstrip(".").split("<")]
    if doc != calc:
        print("ORDER FAIL\n doc ", doc, "\n calc", calc); return 1
    # n, L, E, период у I4 и I5 — из файла решений, а не из карточки
    d = dec(); rows = ladder_rows(); bad = []
    for s in d["steps"]:
        k = s["id"]
        if k in rows:
            cx, cfg = s["cx"], s["cfg"]
            exp = dict(n=int(cx["features"]), L=int(cfg["cap"]) * 2, E=cx["n_models"] * len(cfg["seeds"]) * 2, refit=cfg["refit"])
            got = {x: rows[k][x] for x in exp}
            if exp != got:
                bad.append((k, exp, got))
    if bad:
        print("ORDER FAIL (карточка против decisions_XG5.json)", bad); return 1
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
    for ln in TXT.splitlines():
        if re.match(r"^\| (XL[1-6]|UPR8\.XG5\.I[45]) ", ln):
            toks = [t for t in re.findall(r"`([^`]+)`", ln) if "/" in t and re.search(r"\.(md|json|csv)$", t.split(",")[0])]
            total += 1
            if not toks:
                bad.append((ln[:30], "нет пути")); continue
            for t in toks:
                p = t.split(",")[0].strip()
                if not (OT / p).exists():
                    bad.append((ln[:30], p))
    if bad or total != 8:
        print("BASIS FAIL", total, bad); return 1
    print("BASIS OK", total, "строк"); return 0


def row(text, pat):
    for ln in text.splitlines():
        if re.search(pat, ln):
            return [c.strip() for c in ln.strip("|").split("|")]
    raise SystemExit(f"нет строки {pat}")


def checks():
    g = goal()
    fix = fixv()
    out = [("цель h5 в TSELI_12.csv", None, ru(g, 3)), ("порог 0,97×цель", None, ru(0.97 * g, 4))]
    d1, i5 = fix["T2S2.D1"], fix["UPR8.XG5.I5"]
    out += [("D1 dev", None, ru(d1["m17_dev"], 4)), ("D1 full", None, ru(d1["m17_full_cal"], 4)),
            ("I5 dev", None, ru(i5["m17_dev"], 4)), ("I5 full", None, ru(i5["m17_full_cal"], 4)),
            ("I5 full КЛ0", None, ru(i5["m17_full_raw"], 4)),
            ("K2 full", None, ru(fix["T2S5.K2"]["m17_full_cal"], 4)),
            ("S I5", None, ru((g - i5["m17_full_cal"]) / g * 100, 1))]
    d = dec()
    st = {s["id"]: s for s in d["steps"]}
    i5s, i4, g2 = st["UPR8.XG5.I5"], st["UPR8.XG5.I4"], st["UPR8.XG5.G200"]
    sel = {s["id"]: [r for r in s["cal_rows"] if r["selected"]][0] for s in d["steps"]}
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
            ("G200 годы max", None, ru(max(g2["vs_exact"]["stab"]["years"].values()), 2)),
            ("I4 кризис против K2", None, ru(i4["vs_base"]["crisis"]["2020-02…04"], 2)),
            ("G200 кризис против K2", None, ru(g2["vs_base"]["crisis"]["2020-02…04"], 2))]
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
    out += [("C1 full в UPR11.md", ru(fix["UPR11.HJ5.C1"]["m17_full_cal"], 4).replace(",", ".") in u11, ru(fix["UPR11.HJ5.C1"]["m17_full_cal"], 4))]
    fin = rd("STAT/FINAL.md")
    r = row(fin, r"^\| XGBoost \| 5 \| T2S2\.D1")
    out += [("p Холма точная", None, r[4].replace(".", ",")), ("p Холма рекомендованная", None, r[7].replace(".", ","))]
    return out


def cmd_numbers():
    bad, n = [], 0
    for name, extra, s in checks():
        n += 1
        if not (s in TXT and (extra is None or extra)):
            bad.append((name, s))
    if bad:
        print("NUMBERS FAIL", bad); return 1
    print(f"NUMBERS OK, сверено {n}"); return 0


def stab_values():
    res = {}
    for s in dec()["steps"]:
        for ref in ("vs_base", "vs_exact"):
            v = s[ref]
            t, y = v["stab"]["tickers"], v["stab"]["years"]
            cr = v["crisis"]["2020-02…04"]
            tk = sum(1 for x in t.values() if x <= 1.0)
            yr = sum(1 for x in y.values() if x <= 1.0)
            b2 = tk >= 14 and yr >= 4 and cr <= 1.0
            b3 = all(x <= 4.5 for x in y.values()) and sum(1 for x in t.values() if x > 4.5) <= 3 and cr <= 4.5
            res[(s["id"].split(".")[-1], ref)] = dict(cells=[str(tk), str(yr), ru(max(t.values()), 2), ru(max(y.values()), 2), ru(cr, 2)], b2=b2, b3=b3)
    return res


def doc_stab_tables():
    """Таблицы потерь из карточки: (ступень, опора) -> ячейки."""
    sec = TXT.split("### Варианты критерия")[1].split("### Остановка")[0]
    head, tail = sec.split("Те же ступени против **базы K2-вида**")
    out = {}
    for part, ref in ((head, "vs_exact"), (tail.split("Опора лестницы")[0], "vs_base")):
        for ln in part.splitlines():
            m = re.match(r"^\| (I6|I5|I4|G200)( \(отклонена в UPR8\))? \|(.+)\|\s*$", ln)
            if m:
                out[(m.group(1), ref)] = [x.strip() for x in m.group(3).split("|")]
    return out


def cmd_stab():
    res, doc = stab_values(), doc_stab_tables()
    print("ступень | опора | бумаг ≤1,0 | лет ≤1,0 | max бумага | max год | кризис | В2 | В3")
    for (n, ref), v in res.items():
        print(f"{n} | {'база K2' if ref == 'vs_base' else 'точная D1'} | " + " | ".join(v["cells"]) + f" | В2 {'да' if v['b2'] else 'нет'} | В3 {'да' if v['b3'] else 'нет'}")
    bad = {k: (doc.get(k), v["cells"]) for k, v in res.items() if doc.get(k) != v["cells"]}
    # вердикты, записанные в тексте карточки (проверяются, а не источник)
    claims = {("I4", "vs_exact"): (False, True), ("I5", "vs_exact"): (False, True), ("I6", "vs_exact"): (True, True), ("G200", "vs_exact"): (False, False),
              ("I4", "vs_base"): (True, True), ("I5", "vs_base"): (True, True), ("I6", "vs_base"): (True, True), ("G200", "vs_base"): (False, False)}
    badv = {k: ((res[k]["b2"], res[k]["b3"]), c) for k, c in claims.items() if (res[k]["b2"], res[k]["b3"]) != c}
    if bad or badv:
        print("STAB FAIL: таблица карточки ≠ файл", bad, "вердикты", badv); return 1
    print("STAB OK"); return 0


def cmd_n():
    pairs = {(r["id"], r["h"]) for r in csv.DictReader(open(OT / "REESTR.csv", encoding="utf-8"))
             if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
    prior = sum(int(r["n"]) for r in csv.DictReader(open(OT / "L0/N_PRIOR.csv", encoding="utf-8")) if r["in_n"] == "yes")
    rows = ladder_rows()
    n_xl = sum(1 for k in rows if k.startswith("XL"))
    n_i = sum(1 for k in rows if k.startswith("UPR8."))
    new = 2 * n_xl + n_i  # XL × КЛ0/КЛ1; у I4, I5 новая только КЛ0 (КЛ1 зарегистрирована в UPR8)
    sp = lambda n: f"{n:,}".replace(",", " ")
    print(f"N {len(pairs)} {prior} {len(pairs) + prior} -> {len(pairs) + prior + new} (новых {new} = 2×{n_xl} + {n_i})")
    ok = sp(len(pairs) + prior) in TXT and sp(len(pairs) + prior + new) in TXT and f"{new} строк" in TXT
    print("N OK" if ok else "N FAIL: числа нет в тексте"); return 0 if ok else 1


def cmd_cons():
    """Последствия В1 — одна формулировка: числа из файлов, повтор в §1, §4, §5, §8, старых чисел нет."""
    g, fix = goal(), fixv()
    xg = [fix[i] for i in ("T2S2.D1", "T2S5.K2", "UPR8.XG5.I5", "T2U.Kv.r2")]
    raw = (min(v["m17_full_raw"] for v in xg), max(v["m17_full_raw"] for v in xg))
    cal = (min(v["m17_full_cal"] for v in xg), max(v["m17_full_cal"] for v in xg))
    S = lambda f: (g - f) / g * 100
    k0 = f"{ru(S(0.80), 1)}–{ru(S(raw[0]), 1)} %"  # D4: нижняя граница full — записанный минимум КЛ0 (0,7450), не округлённая 0,75
    k1 = f"{round(S(0.65))}–{round(S(0.63))} %"
    s1 = ru(S(fix["UPR8.XG5.I5"]["m17_full_cal"]), 1)
    bad = []
    sec = {"§1": BODY.split("## 1.")[1].split("## 2.")[0], "§4": BODY.split("## 4.")[1].split("## 5.")[0],
           "§5": BODY.split("## 5.")[1].split("## 6.")[0], "§8": BODY.split("## 8.")[1]}
    for name, text in sec.items():
        if k0 not in text:
            bad.append((name, "нет " + k0))
        if name != "§8" and "XL3·К0" not in text:
            bad.append((name, "нет XL3·К0"))
    if k1 not in sec["§4"] or k1 not in sec["§5"]:
        bad.append(("К1", "нет " + k1))
    for need in (ru(raw[0], 4), ru(raw[1], 4), f"{ru(cal[0], 4)}–{ru(cal[1], 4)}", s1 + " %"):
        if need not in BODY:
            bad.append(("число", need))
    lo = f"{ru(raw[0], 4)}–0,80"
    for name, text in sec.items():
        if name != "§8" and lo not in text:
            bad.append((name, "нет границы full " + lo))
    for old in ("19–32 %", "14–20 %", "0,63–0,75", "почти не сократится", "0,75–0,80", "14,0–19,4"):
        if old in BODY:
            bad.append(("старая формулировка", old))
    if bad:
        print("CONS FAIL", bad); return 1
    print(f"CONS OK: В1 → {k0} (К1 {k1}); запас I5 {s1} %; КЛ0 full {ru(raw[0], 4)}…{ru(raw[1], 4)}; КЛ1 {ru(cal[0], 4)}…{ru(cal[1], 4)}"); return 0


def cmd_spec():
    """Состав ступеней: I5 — из out_sel.txt (jump есть); I4 — состав не записан (cols/topk) и карточка это говорит; XL1, XL2 — без скачка, XL3 — со скачком."""
    d = dec(); st = {s["id"]: s for s in d["steps"]}
    sel = rd("UPR8/verify/out_sel.txt")
    rows = ladder_rows(); bad = []
    c5, c4 = st["UPR8.XG5.I5"]["cfg"], st["UPR8.XG5.I4"]["cfg"]
    if "jump" not in sel.split("отброшены")[0]:
        bad.append("в out_sel.txt у I5 нет скачка")
    if (c5["topk"], c4["topk"], c4["cols"]) != (5, 4, "F7") or any(k in c4 for k in ("features", "inputs", "names")):
        bad.append(("cfg I4 изменился: проверить, записан ли состав", c4))
    if "Состав входов I4 не записан" not in TXT:
        bad.append("в карточке нет оговорки о составе I4")
    for k in ("XL1", "XL2"):
        if not rows[k]["control"] or "jump" in rows[k]["inputs"]:
            bad.append((k, "должен быть контролем без скачка"))
    if not (not rows["XL3"]["control"] and "jump" in rows["XL3"]["inputs"]):
        bad.append(("XL3", "должна быть ступенью со скачком"))
    if bad:
        print("SPEC FAIL", bad); return 1
    print("SPEC OK: I5 со скачком (out_sel.txt); состав I4 не записан (topk 4 из F7), оговорка в карточке; XL1, XL2 контроль, XL3 со скачком"); return 0


def cmd_d4():
    """D4: единое определение В2 (строки upr8/spec.py сверены с файлом; база K2 — основной счёт; D1 — справочно; без (42)); строка «оценки»; старых формулировок нет."""
    spec = (ROOT / "models_v2/gl3v/upr8/spec.py").read_text(encoding="utf-8").splitlines()
    at = lambda n, *w: n <= len(spec) and all(x in spec[n - 1] for x in w)
    bad = []
    if not (at(24, "LIM_PCT") and at(25, "MIN_TICKERS", "MIN_YEARS") and at(26, "CRISIS") and at(27, "GATE_WINDOW") and at(39, '"XG5"', "K2")):
        bad.append("upr8/spec.py: строки 24–27 и 39 не содержат LIM_PCT, MIN_TICKERS/MIN_YEARS, CRISIS, GATE_WINDOW, XG5 (K2)")
    for must in ("upr8/spec.py:24–27", "upr8/spec.py:39", "без условия (42)", "Основной счёт — против базы K2", "Что считается «оценкой»", "Справочно — против точной D1"):
        if must not in BODY:
            bad.append(f"нет «{must}»")
    for old in ("опора — точная D1 или база K2", "(опора этой лестницы)", "Смена опоры — **отступление от UPR8**", "ни одна из них (разрешает владелец"):
        if old in BODY:
            bad.append(f"осталась старая формулировка «{old}»")
    if bad:
        print("D4 FAIL", bad); return 1
    print("D4 OK: В2 против базы K2 без (42), D1 справочно; строки spec.py 24–27, 39 сверены; строка «оценки» есть"); return 0


if __name__ == "__main__":
    f = {"--d4": cmd_d4,"--order": cmd_order, "--mut": cmd_mut, "--basis": cmd_basis, "--numbers": cmd_numbers, "--stab": cmd_stab, "--n": cmd_n,
         "--cons": cmd_cons, "--spec": cmd_spec}
    sys.exit(f[sys.argv[1]]() if len(sys.argv) > 1 and sys.argv[1] in f else 2)
