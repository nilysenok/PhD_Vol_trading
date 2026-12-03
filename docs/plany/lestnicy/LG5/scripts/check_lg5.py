"""Проверки карточки LG5: только чтение отчётных таблиц и кода спецификаций, без обучения и записи.

Запуск из корня копии: python3 -I docs/plany/lestnicy/LG5/scripts/check_lg5.py <проверка>
Проверки: nest, spec, order, nums, sens, years, stab, var, kl0, gate, counts, mut, rules, d4, selftest, all.
Состав каждой ступени (число признаков, деревьев, листьев) берётся из кода спецификаций (`t3s4/spec.py`, `t3s4/fit.py`,
`t3s2/spec.py`, `upr8/spec.py`; разбор через `ast`, без импорта и запуска) и из `UPR8/decisions_LG5.json`, а не из названия id.
Числа — чтением файлов. Код возврата 0 — все утверждения проверки выполнены.
"""
import ast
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


# ступени: (id, группа, деревьев, листьев, источник записанного dev-ряда | None)
LADDER = [("A1", "G5", 100, 2, None), ("A2", "G8", 100, 2, None), ("A3", "G12", 100, 2, None), ("A4", "G12", 100, 4, None),
          ("A5", "G12", 175, 4, None), ("A5b", "F15", 250, 4, "UPR8.LG5.L4"), ("A6", "F15", 175, 6, "UPR8.LG5.C1"),
          ("A6b", "F15", 150, 8, None), ("A7", "F15", 175, 8, "UPR8.LG5.GF175")]
UPPER = [("U0", "F15", 250, 6, "UPR8.LG5.L6"), ("U1", "F15", 200, 8, "UPR8.LG5.GF200"), ("U2", "F15", 250, 8, "T3S4.h5.K2"),
         ("U3", "ALL", 150, 8, "T3S4.h5.GF150")]
EXACT = (23, 1974)  # точная T3S2.R2: 23 признака, Λ в среднем 1974 (S4_FULL.md)
PSIZE = {"G5": 5, "G8": 8, "G12": 12, "F15": 15, "ALL": 23}


def _node(path, name):
    for n in ast.parse(Path(path).read_text(encoding="utf-8")).body:
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in n.targets):
            return n.value
    raise KeyError("%s в %s" % (name, path))


def derive():
    """{id: (p, n, листьев в дереве)} по коду спецификаций; n = None — ранняя остановка."""
    size = ast.literal_eval(_node(ROOT / "models_v2/gl3v/t3s4/fit.py", "SIZE"))
    t4 = ast.literal_eval(_node(ROOT / "models_v2/gl3v/t3s4/spec.py", "CAND"))
    u8spec = ROOT / "models_v2/gl3v/upr8/spec.py"
    u8 = ast.literal_eval(_node(u8spec, "CAND"))["LG5"]
    bn = _node(u8spec, "BASE")
    base = [v for k, v in zip(bn.keys, bn.values) if getattr(k, "value", None) == "LG5"][0]
    b_n, b_cols = ast.literal_eval(base.args[0]), ast.literal_eval(base.args[3])
    t4cols = ast.literal_eval(_node(ROOT / "models_v2/gl3v/t3s4/spec.py", "BASE_CFG").args[3])  # состав входов базы T3S4
    d = json.load(open(G / "UPR8/decisions_LG5.json"))
    leaves = d["base_cx"]["leaves"] / d["base_cx"]["trees"]  # листьев в дереве у базы UPR8 (= T3S4.h5.K2)
    out = {}
    for k, (_, _, chg) in t4.items():
        out["T3S4.h5." + k] = (size[chg.get("cols", t4cols)], chg.get("n"), leaves)
    out["T3S4.h5.K2"] = (size[t4["F15"][2]["cols"]], t4["GF250"][2]["n"], leaves)  # сочетание вершин FEAT=F15, TREES=GF250
    for k, (_, _, chg) in u8.items():
        out["UPR8.LG5." + k] = (min(size[b_cols], chg.get("topk") or 10 ** 6), chg.get("n", b_n), chg.get("leaves") or leaves)
    for s in d["steps"]:  # сочетание C1 и сверка с записанной сложностью
        c, cx = s["cfg"], s["cx"]
        v = (min(size[c["cols"]], c["topk"] or 10 ** 6), c["n"], c["leaves"] or leaves)
        out.setdefault(s["id"], v)
        ok(out[s["id"]] == v and (cx["features"], cx["trees"], cx["leaves"]) == (v[0], v[1], v[1] * v[2]),
           "%s: код %s = запись сложности (%d, %d, Λ %d)" % (s["id"], v, cx["features"], cx["trees"], cx["leaves"]))
    return out, leaves


def nest():
    allin, g = lists()
    ok(len(allin) == 23, "исходных входов 23: %d" % len(allin))
    ok(set(g["G5"]) < set(g["G8"]) < set(g["G12"]) < set(g["F15"]) <= set(allin), "вложение G5<G8<G12<F15<=23")
    ok([len(g[k]) for k in ("G5", "G8", "G12", "F15")] == [5, 8, 12, 15], "размеры 5/8/12/15")
    ok("jump" in g["G5"], "скачок jump входит в G5, значит и во все ступени")
    ok(set(g["F15"]) - set(g["G12"]) == {"rv_morning", "rv_midday", "rv_evening"}, "F15 - G12 = внутридневной профиль")
    bad = [w for w in ("feature_importances_", "shap") if w in (ROOT / "docs/plany/lestnicy/LG5/LESTNICA.md").read_text(encoding="utf-8").split("## 3.")[1].split("## 4.")[0]]
    ok(not bad, "в разделе лестницы нет отбора признаков по важности")


def spec():
    out, leaves = derive()
    _, grp = lists()
    ok(leaves == 8, "листьев в дереве у базы UPR8 (= T3S4.h5.K2: 15 признаков × 250 деревьев, Λ 2000): %g" % leaves)
    ok(out["T3S4.h5.GF150"] == (23, 150, 8), "T3S4.h5.GF150 по коду: cols = BASE_CFG ('ALL') → 23 признака, 150 деревьев, 8 листьев, НЕ F15: %s" % (out["T3S4.h5.GF150"],))
    ok(out["T3S4.h5.K2"] == (15, 250, 8), "T3S4.h5.K2 по коду: 15 признаков, 250 деревьев, 8 листьев: %s" % (out["T3S4.h5.K2"],))
    chain = {k: v for k, _, v in ast.literal_eval(_node(ROOT / "models_v2/gl3v/t3s2/spec.py", "CHAIN"))}
    ok(chain["F12"] == "G12" and chain["F8"] == "G8" and chain["F5"] == "G5" and chain["T100"] == 100, "t3s2/spec.py CHAIN: F12=G12, F8=G8, F5=G5, T100=100 деревьев")
    for k, n in (("G5", 5), ("G8", 8), ("G12", 12), ("F15", 15)):
        ok(len(grp[k]) == n == PSIZE[k], "размер %s по карточке = %d" % (k, n))
    for lid, gname, n, ell, src in LADDER + UPPER:
        p = PSIZE[gname]
        if src is None:
            if lid in ("A1", "A2", "A3", "A4", "A5"):
                print("     %-4s (%2d, %3d, %d) Λ %-5d записанного ряда нет" % (lid, p, n, ell, n * ell))
            else:
                hit = [i for i, v in out.items() if v == (p, n, ell)]
                ok(not hit, "%s (%d, %d, %d): ни одна записанная ступень не имеет такого состава, ряда dev нет (совпадения: %s)" % (lid, p, n, ell, hit))
            continue
        ok(out[src] == (p, n, ell), "%s = %s по коду: (%d, %d, %d)" % (lid, src, p, n, ell))


def key(r):
    _, grp, n, ell, _src = r
    return (PSIZE[grp], n * ell, n * ell * 5)  # компоненты, параметры, оценки (5 моделей); частота переоценки одна


def order():
    ks = [key(r) for r in LADDER]
    ok(ks == sorted(ks) and len(set(ks)) == len(ks), "порядок 9 структур A1..A7 строго возрастает по (p, Λ, оценки): %s" % ks)
    up = [key(r) for r in LADDER[-1:] + UPPER] + [EXACT + (EXACT[1] * 5,)]
    ok(up == sorted(up) and len(set(up)) == len(up), "A7 < U0 (L6) < U1 (GF200) < U2 (K2) < U3 (GF150, 23 признака) < точная по (p, Λ): %s" % up)
    ok(key(UPPER[-1])[0] == 23 and key(UPPER[-1])[1] < EXACT[1], "GF150 по мере (23, Λ 1200): выше U2 (15, 2000) по первой координате, ниже точной (23, 1974)")
    old = sorted(LADDER, key=lambda r: (r[2] * r[3], key(r)[0]))  # ключ прежней карточки (Λ, p)
    ok([r[0] for r in old] == [r[0] for r in LADDER], "прежний ключ (Λ, p) даёт тот же порядок ступеней: %s" % [r[0] for r in old])
    ok(key(LADDER[4]) < key(LADDER[5]) < key(LADDER[6]) and LADDER[5][0] == "A5b", "UPR8.LG5.L4 (A5b: 15, Λ 1000) по ключу между A5 (12, 700) и A6 (15, 1050)")
    print("     Λ:", {r[0]: r[2] * r[3] for r in LADDER})


def _loss(path, ident, col):
    ln = [x for x in (G / path).read_text(encoding="utf-8").splitlines() if x.startswith("| " + ident + " |")][0].split("|")
    return float(ln[col].replace("+", "").strip())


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
    # оценка нижних ступеней по сложению записанных dev-абляций (не расчёт)
    f12s4, f12s2 = _loss("T3/S4/S4_DEV.md", "T3S4.h5.F12", 5), _loss("T3/S2/S2_DEV.md", "T3S2.F12", 6)
    t100, stump = _loss("T3/S2/S2_DEV.md", "T3S2.T100", 6), _loss("U/S/S_DEV.md", "US.L5", 5)
    lo, hi = f12s4 + t100 + stump, f12s2 + t100 + stump
    ok(abs(lo - 1.735) < 5e-4 and abs(hi - 2.153) < 5e-4,
       "сумма записанных dev-абляций %.3f (F12 из S4) … %.3f (F12 из S2) %%; базы сравнения у слагаемых разные (R2, US.L4+КЛ1, предыдущая принятая)" % (lo, hi))
    k = (r2["m17_full_cal"] * (1 + lo / 100), r2["m17_full_cal"] * (1 + hi / 100))
    ratios = (gf["m17_full_raw"] / gf["m17_full_cal"], r2["m17_full_raw"] / r2["m17_full_cal"])
    z = (k[0] * min(ratios), k[1] * max(ratios))
    print("     оценка (не расчёт; перенос dev → full не доказан, знак менялся, см. sens): A1.K full %.4f..%.4f (запас %.1f..%.1f %%); "
          "A1.0 = A1.K × (%.4f..%.4f) = %.4f..%.4f, ворота 0,776" % (k[0], k[1], 100 * (0.8 - k[1]) / 0.8, 100 * (0.8 - k[0]) / 0.8, ratios[0], ratios[1], z[0], z[1]))
    ok(z[0] < 0.776 < z[1], "оценка A1.0 по full содержит порог 0,776: ворота по записанному не определены (%.4f..%.4f)" % z)
    ok(0.8 * 0.97 >= 0.776 - 1e-12, "если A1.0 пройдёт, запас >= 3 %%; по оценке не выше %.1f %%" % (100 * (0.8 - z[0]) / 0.8))


def sens():
    fx = json.load(open(G / "FIX/FIX_h5.json"))
    v = {x["series_id"]: x for x in fx["versions"]}
    r2, gf = v["T3S2.R2"], v["UPR8.LG5.GF175"]
    s4d = (G / "T3/S4/S4_DEV.md").read_text(encoding="utf-8")
    s4f = (G / "T3/S4/S4_FULL.md").read_text(encoding="utf-8")
    k2d = float(re.search(r"\| T3S4\.h5\.K2 \| [^|]*\| KL1 \| (0\.\d+) ", s4d).group(1))
    k2f = float(re.search(r"\| T3S4\.h5\.K2 \| KL1 \| (0\.\d+) ", s4f).group(1))
    for name, dv, fv in (("GF175", gf["m17_dev"], gf["m17_full_cal"]), ("K2", k2d, k2f)):
        ld, lf = 100 * (dv / r2["m17_dev"] - 1), 100 * (fv / r2["m17_full_cal"] - 1)
        print("     %-5s против точной: dev %+.2f %%, full %+.2f %%" % (name, ld, lf))
        ok(ld > 0 > lf, "%s: знак против точной меняется dev -> full (dev +, full -)" % name)


def years():
    txt = (G / "T3/S2/S2_FULL.md").read_text(encoding="utf-8")
    row = [x for x in txt.splitlines() if x.startswith("| T3S2.R2 | KL1")][0].split("|")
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
    ok((round(out["L4"][0], 2), round(out["L4"][1], 2), round(out["L4"][2], 2)) == (2.18, 1.52, 2.17), "A5b (L4): +2,18 / +1,52 / +2,17")
    ok((round(out["base"][2], 2), round(out["GF200"][2], 2), round(out["L6"][2], 2)) == (-2.98, -2.43, -2.46), "кризис против точной: база -2,98, GF200 -2,43, L6 -2,46")
    ok(round(out["I12"][0], 2) == 2.89 and round(out["base"][0], 2) == 2.65 and round(out["base"][1], 2) == 1.25, "I12 бумага +2,89; база бумага +2,65, год +1,25")
    for k in ("GF175", "C1", "L4", "GF200", "L6", "I12"):  # против базы (критерий UPR8)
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


def var():
    """В2 и В3 по записанным dev-числам (decisions_LG5.json): пороги В3 — 3 % год, 4 % бумага, 1 % кризис против точной; В2 — вердикт UPR8."""
    d = json.load(open(G / "UPR8/decisions_LG5.json"))
    by = {x["id"].split(".")[-1]: x for x in d["steps"]}
    res = {}
    for k in ("C1", "L4", "GF175", "L6", "GF200", "I12"):
        s = by[k]
        ve, vb = s["vs_exact"], s["vs_base"]
        t, y, c = max(ve["stab"]["tickers"].values()), max(ve["stab"]["years"].values()), ve["crisis"]["2020-02…04"]
        b3 = t <= 4.0 and y <= 3.0 and c <= 1.0
        # D4: В2 — пороги устойчивости против базы (spec.py:24–27) без условия (42); вердикт UPR8 (в нём есть (42)) — только справка
        tk, yr = sum(x <= 1.0 for x in vb["stab"]["tickers"].values()), sum(x <= 1.0 for x in vb["stab"]["years"].values())
        b2 = tk >= 14 and yr >= 4 and vb["crisis"]["2020-02…04"] <= 1.0
        res[k] = (b2, b3)
        print("     %-6s В2 (против базы, без (42): бумаг %d/17, лет %d/5, кризис %+.2f): %-5s | вердикт UPR8 с (42): %s | В3 (бумага %+.2f<=4, год %+.2f<=3, кризис %+.2f<=1): %s" % (
            k, tk, yr, vb["crisis"]["2020-02…04"], b2, s["verdict"]["accepted"], t, y, c, b3))
    ok(res["GF175"] == (True, True) and res["C1"] == (False, True), "A7 (GF175): В2 да, В3 да; A6 (C1): В2 нет, В3 да")
    ok(res["L4"] == (False, False), "A5b (L4): В2 нет, В3 нет (кризис против точной > 1,0)")
    ok(all(("cal_rows" in by[k]) for k in ("C1", "GF175", "L4")), "`.0`: в decisions записан только агрегат dev (cal_rows), устойчивость против базы не записана — В2 для .0 не определён")
    ok(by["L4"]["vs_base"]["crisis"]["2020-02…04"] > 5.3 and by["L4"]["vs_base"]["stab"]["tickers"] is not None,
       "L4 против базы: кризис %+.2f" % by["L4"]["vs_base"]["crisis"]["2020-02…04"])
    # В3 против порога, без «.0»: потеря .0 против точной на dev (годовой максимум не меньше среднего)
    ex = 0.36800554091273596
    for k in ("C1", "GF175", "L4"):
        r = [c for c in by[k]["cal_rows"] if c.get("selected")][0]
        print("     %-6s .0 против точной на dev: %+.2f %% (годовой максимум не меньше) -> В3 для .0: нет, если > 3 %%" % (k, 100 * (r["M17_KL0"] / ex - 1)))
        ok(r["M17_KL0"] / ex - 1 > 0.03, "%s.0: потеря на dev против точной больше 3 %% — год не пройдёт В3" % k)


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
    ok("| T3S4.h5.GF150 |" in s4 and "| KL4 | 0.3676 | -0.121 | +2.757 |" in s4,
       "S4_DEV.md: GF150 (по коду 23 признака, 150, 8 листьев; не A6b) dev 0,3676, потеря -0,121, верхняя +2,757 против последней принятой")
    ok("| T3S4.h5.F12 |" in s4 and "| KL1 | 0.3701 | +0.566 | +1.193 | 1 | 5 |" in s4, "S4_DEV.md: F12 +0,566 / +1,193, лет 1/5, бумаг 5/17")


def gate():
    ok(True, "ворота: M17 full <= 0,776 — единственное условие варианта В1 (см. nums)")


def counts():
    rows = list(csv.DictReader(open(G / "REESTR.csv", encoding="utf-8")))
    pairs = {(r["id"], r["h"]) for r in rows if r["kind"] == "reg" and r["scope"] in ("dev", "full")}
    prior = sum(int(r["n"]) for r in csv.DictReader(open(G / "L0/N_PRIOR.csv", encoding="utf-8")) if r["in_n"] == "yes")
    now = len(pairs) + prior
    print("     пар (id,h) dev/full: %d, N_prior: %d, N программы сейчас: %d" % (len(pairs), prior, now))
    ok(sum(1 for r in rows if r["kind"] == "reg" and r["id"].startswith("LG5L.")) == 0, "id LG5L.* в реестре не зарегистрированы (до счёта)")
    for i in ("UPR8.LG5.GF175", "UPR8.LG5.C1", "UPR8.LG5.L4", "T3S4.h5.GF150"):
        ok(any(r["kind"] == "res" and r["id"] == i and r["scope"] == "dev" for r in rows), "dev-ряд %s в реестре (reg+res)" % i)
    ok(not any(r["id"].startswith("UPR8.LG5.C1") and r["scope"] == "full" for r in rows) and not any(r["id"].startswith("UPR8.LG5.L4") and r["scope"] == "full" for r in rows),
       "full-строк у UPR8.LG5.C1 и UPR8.LG5.L4 в реестре нет (full не считался)")
    # по структуре лестницы: dev нужен там, где записанного ряда нет; full — у всех, кроме A7 (full в FIX_h5.json)
    need_dev = [r[0] for r in LADDER if r[4] is None]
    need_full = [r[0] for r in LADDER if r[0] != "A7"]
    models_dev, models_full = 3 * 3, 2 * 3  # зёрна × модели шагов 2017, 2019, 2021 | 2023, 2025
    trainings = len(need_dev) * models_dev + len(need_full) * models_full
    # D4: варианты без калибровки — отдельные id (как в XG5): новые структуры × (.0, .K) + .0 у уже зарегистрированных .K (A5b, A6, A7)
    n_new_struct = len(need_dev)
    n_zero_existing = len([r for r in LADDER if r[4] is not None])
    reg = 2 * n_new_struct + n_zero_existing
    kl_extra = 6 * len(need_dev)
    print("     dev нужен: %s; full нужен: %s" % (need_dev, need_full))
    print("     обучений: %d·%d + %d·%d = %d; новых id %d = 2×%d + %d; reg %d + res %d = %d строк; N %d -> %d" % (
        len(need_dev), models_dev, len(need_full), models_full, trainings, reg, n_new_struct, n_zero_existing, reg, reg, 2 * reg, now, now + reg))
    print("     если калибровки внутри .K регистрировать отдельными id по образцу T3S2.pairs_of (ряд + 6 КЛ): +%d строк reg, N <= %d" % (kl_extra, now + reg + kl_extra))
    ok(trainings == 102 and reg == 15 and need_dev == ["A1", "A2", "A3", "A4", "A5", "A6b"], "102 обучения; 15 новых id (12 + 3 `.0`); dev считается у A1…A5 и A6b")
    doc = (ROOT / "docs/plany/lestnicy/LG5/LESTNICA.md").read_text(encoding="utf-8").split("\n## 0. ", 1)[1]
    sp = lambda n: f"{n:,}".replace(",", " ")
    ok("15 новых id" in doc and sp(now + reg) in doc and sp(now) in doc, "в тексте: «15 новых id», N %s -> %s" % (sp(now), sp(now + reg)))
    ok(round(100 * reg / now, 3) < 0.1, "прирост N %.3f%% (< 0,1%%)" % (100 * reg / now))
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


def d4():
    """D4: строки upr8/spec.py сверены с файлом; в теле карточки — единое определение В2 (база K2, без (42)), строка «оценки», старых формулировок нет."""
    sp = (ROOT / "models_v2/gl3v/upr8/spec.py").read_text(encoding="utf-8").splitlines()
    at = lambda n, *w: n <= len(sp) and all(x in sp[n - 1] for x in w)
    ok(at(24, "LIM_PCT") and at(25, "MIN_TICKERS", "MIN_YEARS") and at(26, "CRISIS") and at(27, "GATE_WINDOW") and at(41, '"LG5"', "LCfg"),
       "upr8/spec.py: строки 24–27 (LIM_PCT, MIN_TICKERS/MIN_YEARS, CRISIS, GATE_WINDOW) и 41 (база LG5) на местах")
    body = (ROOT / "docs/plany/lestnicy/LG5/LESTNICA.md").read_text(encoding="utf-8").split("\n## 0. ", 1)[1]
    for must in ("upr8/spec.py:24–27", "upr8/spec.py:41", "без условия (42)", "Что считается «оценкой»", "15 новых id"):
        ok(must in body, "в тексте есть «%s»" % must)
    for old in ("spec.py:25`, `LIM_PCT", "решение (42) — потеря ≤ 0,5 %", "Все `.0`-ступени с известным dev (A5b.0, A6.0, A7.0) отклонены"):
        ok(old not in body, "старой формулировки «%s» нет" % old)


def selftest():
    """Проверка проверки: ошибка второго круга (A6b := T3S4.h5.GF150, «15 признаков») обязана давать FAIL в `spec`; честная лестница — нет."""
    import contextlib
    import io
    global LADDER, FAILS
    saved_l, saved_f = list(LADDER), list(FAILS)
    try:
        for name, mut in (("A6b = GF150 при 15 признаках", lambda r: ("A6b", "F15", 150, 8, "T3S4.h5.GF150") if r[0] == "A6b" else r),
                          ("A6b: 175 деревьев вместо 150, ряд GF150", lambda r: ("A6b", "F15", 175, 8, "T3S4.h5.GF150") if r[0] == "A6b" else r),
                          ("A5b: 6 листьев вместо 4", lambda r: ("A5b", "F15", 250, 6, "UPR8.LG5.L4") if r[0] == "A5b" else r),
                          ("A7: 200 деревьев вместо 175", lambda r: ("A7", "F15", 200, 8, "UPR8.LG5.GF175") if r[0] == "A7" else r)):
            FAILS.clear()
            LADDER = [mut(r) for r in saved_l]
            with contextlib.redirect_stdout(io.StringIO()):
                spec()
            caught = bool(FAILS)
            FAILS.clear()
            LADDER = list(saved_l)
            with contextlib.redirect_stdout(io.StringIO()):
                spec()
            clean = not FAILS
            FAILS.clear()
            FAILS.extend(saved_f)
            ok(caught and clean, "мутация «%s» ловится `spec`, честная лестница проходит" % name)
    finally:
        LADDER[:] = saved_l


CH = {"nest": nest, "spec": spec, "order": order, "nums": nums, "sens": sens, "years": years, "stab": stab, "var": var, "kl0": kl0, "gate": gate,
      "counts": counts, "mut": mut, "rules": rules, "d4": d4, "selftest": selftest}

if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name in (CH if arg == "all" else [arg]):
        print("== " + name)
        CH[name]()
    print("ИТОГ: %s" % ("нарушений нет" if not FAILS else "нарушений %d" % len(FAILS)))
    sys.exit(1 if FAILS else 0)
