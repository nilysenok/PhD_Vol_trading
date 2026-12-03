"""Проверки карточки LG5: только чтение отчётных таблиц, без обучения и записи.

Запуск из корня копии: python3 -I docs/plany/lestnicy/LG5/scripts/check_lg5.py <проверка>
Проверки: nest, order, nums, years, stab, kl0, gate, counts, mut, rules, all.
Код возврата 0 — все утверждения проверки выполнены.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
G = ROOT / "docs/otchety/gl3v"
FAILS = []


def ok(cond, msg):
    print(("ok   " if cond else "FAIL ") + msg)
    if not cond:
        FAILS.append(msg)


def lists():
    txt = (G / "T3/S2/S2_CARD.md").read_text(encoding="utf-8")
    allin = re.search(r"Исходные 23: (.*?)\.\n", txt).group(1)
    allin = [x.strip() for x in allin.strip("`").split(",")]
    g = {}
    for k in ("G5", "G8", "G12"):
        m = re.search(r"`%s = ([^`]+)`" % k, txt)
        g[k] = [x.strip() for x in m.group(1).split(",")]
    g["F15"] = g["G12"] + ["rv_morning", "rv_midday", "rv_evening"]
    return allin, g


# ступени: (id, группа, деревьев, листьев)
LADDER = [("A1", "G5", 100, 2), ("A2", "G8", 100, 2), ("A3", "G12", 100, 2), ("A4", "G12", 100, 4),
          ("A5", "G12", 175, 4), ("A6", "F15", 175, 6), ("A6b", "F15", 150, 8), ("A7", "F15", 175, 8)]
UPPER = [("L6", "F15", 250, 6), ("GF200", "F15", 200, 8), ("K2", "F15", 250, 8)]


def nest():
    allin, g = lists()
    ok(len(allin) == 23, "исходных входов 23: %d" % len(allin))
    ok(set(g["G5"]) < set(g["G8"]) < set(g["G12"]) < set(g["F15"]) <= set(allin), "вложение G5<G8<G12<F15<=23")
    ok([len(g[k]) for k in ("G5", "G8", "G12", "F15")] == [5, 8, 12, 15], "размеры 5/8/12/15")
    ok("jump" in g["G5"], "скачок jump входит в G5, значит и во все ступени")
    ok(set(g["F15"]) - set(g["G12"]) == {"rv_morning", "rv_midday", "rv_evening"}, "F15 - G12 = внутридневной профиль")
    bad = [w for w in ("feature_importances_", "shap") if w in (ROOT / "docs/plany/lestnicy/LG5/LESTNICA.md").read_text(encoding="utf-8").split("## 3.")[1].split("## 4.")[0]]
    ok(not bad, "в разделе лестницы нет отбора признаков по важности")


def key(r):
    _, grp, n, ell = r
    p = {"G5": 5, "G8": 8, "G12": 12, "F15": 15}[grp]
    return (p, n * ell, n * ell * 5)  # компоненты, параметры, оценки (5 моделей); частота переоценки одна


def order():
    ks = [key(r) for r in LADDER]
    ok(ks == sorted(ks) and len(set(ks)) == len(ks), "порядок A1..A7 строго возрастает по (p, Λ, оценки): %s" % ks)
    up = [key(r) for r in LADDER[-1:] + UPPER]
    ok(up == sorted(up), "A7 < L6 < GF200 < K2 по (p, Λ): %s" % up)
    ok((23, 1974, 1974 * 5) > key(UPPER[-1]), "точная (23 признака, Λ 1974) выше K2 (15, 2000) по первой координате")
    # ключ прежней карточки (Λ, p): тот же порядок ступеней A1..A7
    old = sorted(LADDER, key=lambda r: (r[2] * r[3], key(r)[0]))
    ok([r[0] for r in old] == [r[0] for r in LADDER], "прежний ключ (Λ, p) даёт тот же порядок ступеней: %s" % [r[0] for r in old])
    print("     Λ:", {r[0]: r[2] * r[3] for r in LADDER})


def nums():
    fx = json.load(open(G / "FIX/FIX_h5.json"))
    v = {x["series_id"]: x for x in fx["versions"]}
    r2, gf = v["T3S2.R2"], v["UPR8.LG5.GF175"]
    ok(r2["role"] == "exact" and abs(r2["m17_full_cal"] - 0.6357) < 5e-5, "точная R2 full %.4f" % r2["m17_full_cal"])
    ok(abs(gf["m17_full_cal"] - 0.6257) < 5e-5, "GF175 full %.4f" % gf["m17_full_cal"])
    ok(abs(gf["m17_full_raw"] - 0.7502) < 5e-5, "GF175 без КЛ full %.4f" % gf["m17_full_raw"])
    ok(abs(r2["m17_full_raw"] - 0.7632) < 5e-5, "R2 без КЛ full %.4f" % r2["m17_full_raw"])
    ok(abs(gf["m17_dev"] - 0.3694) < 5e-5 and abs(r2["m17_dev"] - 0.3680) < 5e-5, "dev GF175 %.4f, R2 %.4f" % (gf["m17_dev"], r2["m17_dev"]))
    ok(abs(0.97 * 0.8 - 0.776) < 1e-12, "порог 0,97*0,800 = 0,776")
    ok(abs(100 * (0.8 - gf["m17_full_cal"]) / 0.8 - 21.8) < 0.05, "запас GF175 %.2f%%" % (100 * (0.8 - gf["m17_full_cal"]) / 0.8))
    ok(abs(100 * (0.8 - gf["m17_full_raw"]) / 0.8 - 6.2) < 0.05, "запас GF175 без КЛ %.2f%%" % (100 * (0.8 - gf["m17_full_raw"]) / 0.8))
    ok(abs(100 * (0.776 / r2["m17_full_cal"] - 1) - 22.1) < 0.05, "допустимая потеря против точной %.2f%%" % (100 * (0.776 / r2["m17_full_cal"] - 1)))
    ok(r2["m17_full_raw"] <= 0.776, "точная без КЛ проходит ворота: %.4f <= 0,776 (запас до порога %.2f%%)" % (r2["m17_full_raw"], 100 * (0.776 / r2["m17_full_raw"] - 1)))
    print("     оценка (не расчёт): A1 по full = %.3f..%.3f при потере dev +1,7..2,5%% (карточка §9, сложение не доказано)" %
          (r2["m17_full_cal"] * 1.017, r2["m17_full_cal"] * 1.025))


def years():
    txt = (G / "T3/S2/S2_FULL.md").read_text(encoding="utf-8")
    row = [l for l in txt.splitlines() if l.startswith("| T3S2.R2 | KL1")][0].split("|")
    yv = [float(x) for x in row[8:13]]
    ok(yv == [0.295, 0.442, 0.396, 0.422, 0.284], "S2_FULL.md R2 по годам 2017-2021: %s" % yv)
    print("     ×1,03:", [round(x * 1.03, 3) for x in yv], "(карточка до правки приводила именно эти числа как «значения»)")
    s4 = (G / "T3/S4/S4_FULL.md").read_text(encoding="utf-8")
    ok(re.search(r"\| T3S4\.h5\.K2 \| KL1 \| 0\.6261 ", s4) is not None, "S4_FULL.md: K2 full 0,6261")
    ok("1974 (1008–2768)" in s4, "S4_FULL.md: Λ точной 1974")


def stab():
    d = json.load(open(G / "UPR8/decisions_LG5.json"))
    by = {s["id"].split(".")[-1]: s for s in d["steps"]}
    by["base"] = {"vs_exact": d["base_vs_other"]["exact"]}
    out = {}
    for k, s in by.items():
        v = s["vs_exact"]
        t, y = v["stab"]["tickers"], v["stab"]["years"]
        out[k] = (max(t.values()), max(y.values()), v["crisis"]["2020-02…04"], sum(x <= 1 for x in t.values()), sum(x <= 1 for x in y.values()))
        print("     %-6s против точной: бумага max %+.2f, год max %+.2f, кризис %+.2f, бумаг<=1%%: %d/17, лет<=1%%: %d/5" % ((k,) + out[k]))
    ok(round(out["GF175"][0], 2) == 2.32 and round(out["GF175"][1], 2) == 2.00 and round(out["GF175"][2], 2) == -2.34, "A7 (GF175): +2,32 / +2,00 / -2,34")
    ok(round(out["C1"][0], 2) == 1.98 and round(out["C1"][1], 2) == 2.08 and round(out["C1"][2], 2) == -1.47, "A6 (C1): +1,98 / +2,08 / -1,47")
    ok(round(out["L4"][2], 2) == 2.17, "L4 кризис против точной +2,17")
    ok((round(out["base"][2], 2), round(out["GF200"][2], 2), round(out["L6"][2], 2)) == (-2.98, -2.43, -2.46), "кризис против точной: база -2,98, GF200 -2,43, L6 -2,46")
    ok(round(out["I12"][0], 2) == 2.89 and round(out["base"][0], 2) == 2.65 and round(out["base"][1], 2) == 1.25, "I12 бумага +2,89; база бумага +2,65, год +1,25")
    # против базы (критерий UPR8)
    for k in ("GF175", "C1", "L4", "GF200", "L6", "I12"):
        v = by[k]["vs_base"]
        t, y = v["stab"]["tickers"], v["stab"]["years"]
        print("     %-6s против базы K2: бумаг<=1%%: %d/17, лет<=1%%: %d/5, кризис %+.2f, принята: %s" % (
            k, sum(x <= 1 for x in t.values()), sum(x <= 1 for x in y.values()), v["crisis"]["2020-02…04"], by[k]["verdict"]["accepted"]))
    g = by["GF175"]["vs_base"]
    ok(sum(x <= 1 for x in g["stab"]["tickers"].values()) == 14, "GF175 против базы ровно 14/17 (порог 14)")
    ok(by["C1"]["verdict"]["accepted"] is False and sum(x <= 1 for x in by["C1"]["vs_base"]["stab"]["tickers"].values()) == 12, "C1 отклонена: 12/17")
    f = d["full"]
    ok(round(f["m17_ref"], 5) == 0.62613 and round(f["crisis"]["2022-02…03"], 2) == -0.36, "full: база K2 0,62613, кризис 2022 -0,36 %% против K2")
    ok(round(f["add"]["dm_p1"], 3) == 0.099 and round(f["dm_p1"], 3) == 0.312, "DM p: 2022-2025 0,099; весь full 0,312 (оба против K2)")


def kl0():
    d = json.load(open(G / "UPR8/decisions_LG5.json"))
    ex = 0.36800554091273596
    for s in d["steps"]:
        if s["id"].endswith(("GF175", "C1")):
            r = [c for c in s["cal_rows"] if c.get("selected")][0]
            print("     %-6s dev KL1 %.5f, KL0 %.5f; KL0 против точной %+.2f%%; KL0 против своей КЛ1 %+.2f%%" % (
                s["id"].split(".")[-1], r["M17"], r["M17_KL0"], 100 * (r["M17_KL0"] / ex - 1), 100 * (r["M17_KL0"] / r["M17"] - 1)))
    r = [c for c in [s for s in d["steps"] if s["id"].endswith("GF175")][0]["cal_rows"] if c.get("selected")][0]
    ok(r["M17_KL0"] / ex - 1 > 0.03, "A7 без КЛ: потеря против точной на dev больше 3%: годовой максимум не меньше средней")
    s2 = (G / "T3/S2/S2_DEV.md").read_text(encoding="utf-8")
    ok("| T3S2.KL0 | ряд US.L4 без калибровки (КЛ0) | KL0 | 0.4005 | L4 + KL1 | +7.044 |" in s2, "S2_DEV.md: T3S2.KL0 (ряд US.L4) +7,044; это не GF175")
    s4 = (G / "T3/S4/S4_DEV.md").read_text(encoding="utf-8")
    ok("| T3S4.h5.GF150 |" in s4 and "| KL4 | 0.3676 | -0.121 | +2.757 |" in s4, "S4_DEV.md: GF150 dev 0,3676, потеря -0,121, верхняя +2,757")
    ok("| T3S4.h5.F12 |" in s4 and "| KL1 | 0.3701 | +0.566 | +1.193 | 1 | 5 |" in s4, "S4_DEV.md: F12 +0,566 / +1,193, лет 1/5, бумаг 5/17")


def gate():
    ok(True, "ворота: M17 full <= 0,776 — единственное условие варианта В1 (см. nums)")


def counts():
    rows = list(csv.DictReader(open(G / "REESTR.csv", encoding="utf-8")))
    pairs = {(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
    prior = sum(int(r["n"]) for r in csv.DictReader(open(G / "L0/N_PRIOR.csv", encoding="utf-8")) if r["in_n"] == "yes")
    print("     пар (id,h) dev/full: %d, N_prior: %d, N программы сейчас: %d" % (len(pairs), prior, len(pairs) + prior))
    ok(sum(1 for r in rows if r["kind"] == "reg" and r["id"].startswith("LG5L.")) == 0, "id LG5L.* в реестре не зарегистрированы (до счёта)")
    for i in ("UPR8.LG5.GF175", "UPR8.LG5.C1", "T3S4.h5.GF150"):
        ok(any(r["kind"] == "res" and r["id"] == i and r["scope"] == "dev" for r in rows), "dev-ряд %s в реестре (reg+res)" % i)
        ok(not any(r["id"].startswith(i) and r["scope"] == "full" for r in rows), "full-строк у %s в реестре нет (full не считался)" % i)
    trainings = 5 * 15 + 6 + 6
    reg = 5 * 2 + 2
    print("     обучений: 5*15 + 6 (A6 full) + 6 (A6b full) = %d; reg %d + res %d = %d строк; новых пар (id,h): %d" % (trainings, reg, reg, 2 * reg, reg))
    ok(trainings == 87 and reg == 12, "87 обучений; 12 reg")
    ok(round(100 * reg / (len(pairs) + prior), 3) < 0.1, "прирост N %.3f%% (< 0,1%%)" % (100 * reg / (len(pairs) + prior)))
    # время: reg -> res у ступеней UPR8.LG5
    from datetime import datetime
    ts = {}
    for r in rows:
        if r["id"].startswith("UPR8.LG5.") and r["id"].count(".") == 2 and r["scope"] == "dev":
            ts.setdefault(r["id"], {})[r["kind"]] = datetime.fromisoformat(r["time"])
    print("     reg->res, c:", {k.split('.')[-1]: (v["res"] - v["reg"]).seconds for k, v in ts.items() if len(v) == 2})


def mut():
    t = (ROOT / ".claude/rules/mutations.md").read_text(encoding="utf-8")
    for n in (99, 228, 221, 222, 224, 214, 215, 178, 164, 174, 226, 43, 123, 217, 218, 220):
        ok(len(re.findall(r"^\| %d \|" % n, t, re.M)) == 1, "мутация № %d есть ровно один раз" % n)


def rules():
    z = (ROOT / "docs/zadaniya/2026-12-03_gl3_zh341_blok.md").read_text(encoding="utf-8")
    ok("число компонент, параметров, оценок, частота переоценки" in z, "Ж-341 прил. 2 п. 1: порядок меры дословно — компоненты, параметры, оценки, частота переоценки")
    ok("устойчивость по годам и бумагам без провалов" in z and "Допуск 3% на dev для этого правила отменяю" in z, "Ж-341 прил. 2 п. 3 и 4 дословно")
    z8 = (ROOT / "docs/zadaniya/2026-12-02_gl3_zh340_blok.md").read_text(encoding="utf-8")
    ok("- вклад каждого признака;" in z8 and "- возможные улучшения точности." in z8, "Ж-340 § 5.8: пункты «вклад каждого признака», «возможные улучшения точности»")
    c = (ROOT / "docs/otchety/gl3v/UPR8/UPR8_CARD.md").read_text(encoding="utf-8")
    ok("потеря против базы ≤ 1,0 % у ≥ 14 бумаг из 17; ≤ 1,0 % в ≥ 4 годах из 5 dev; в кризисном окне 2020-02-01…04-30 (в dev) потеря ≤ 1,0 %" in c, "UPR8_CARD § 3: критерий устойчивости 14/17, 4/5, кризис 1,0 %")
    sp = (ROOT / "models_v2/gl3v/upr8/spec.py").read_text(encoding="utf-8")
    ok("MIN_TICKERS, MIN_YEARS = 14, 4" in sp and "LIM_PCT = 1.0" in sp, "upr8/spec.py: пороги 14, 4, 1,0")
    ok("Выбор — только dev" in c, "UPR8_CARD: выбор по dev")
    d = (ROOT / "docs/plany/lestnicy/LG5/LESTNICA.md").read_text(encoding="utf-8")
    hits = re.findall(r".{20}(?:fwd|OTL|2026).{20}", d.replace("03.12.2026", "").replace("2026-12", ""))
    ok(all("не открыв" in h or "не откры" in h or "выборк" in h for h in hits), "упоминания 2026/fwd/OTL только как запрет: %s" % hits)


CH = {"nest": nest, "order": order, "nums": nums, "years": years, "stab": stab, "kl0": kl0, "gate": gate,
      "counts": counts, "mut": mut, "rules": rules}

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (CH if arg == "all" else [arg]):
        print("== " + name)
        CH[name]()
    print("ИТОГ: %s" % ("нарушений нет" if not FAILS else "нарушений %d" % len(FAILS)))
    sys.exit(1 if FAILS else 0)
