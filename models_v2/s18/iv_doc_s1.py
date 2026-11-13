"""S-IV-DOC, разделы 1–4 отчёта `S_IV_REPORT.md`: вердикт (одна функция), первая таблица (абсолютные QLIKE), добавочный эффект, защита А и Б, годы и срезы.
Все числа — из таблиц `S_IV_*.csv` (`t` — словарь таблиц `iv_eval.KEYS`); ни одного вписанного результата. Только чтение."""
from __future__ import annotations

import pandas as pd

from models_v2.s18 import iv_eval_cfg as C
from models_v2.s18.z_doc_fmt import ci, md, pv, sgn

LOSS = "Δ в % QLIKE базы, минус — ниже потеря"
ADD = ("Δ(S-IVC к S-RCK), % — цена закрепления уровня в R", "Δ(S-IV к S-IVF), % — вклад правила выбора", "Δ(S-IVL к S-IV), % — связь")


def verdict(delta, p_holm, p_spa, base: str) -> str:
    """Формулировка разд. 7.4 — единственное место, где рождаются слова «лучше» и «подтверждено» (класс № 182 б)."""
    if delta < 0 and p_holm < 0.05 and p_spa < 0.05:
        return "лучше %s; подтверждено" % base
    if delta < 0:
        return "численно лучше %s; не подтверждено (p Холма N ≥ 0,05 или p SPA ≥ 0,05)" % base
    return "численно не лучше %s; не подтверждено" % base


def first_table(tb: pd.DataFrame) -> list:
    a = pd.DataFrame({"ряд": tb["series"], "первая t⁺": tb["first_tplus"], "последняя t⁺": tb["last_tplus"], "n": tb["n"].astype(int), "QLIKE": ["%.6f" % x for x in tb["qlike"]]})
    for b in ("S-RCK", "S-IVC", "S-IVP"):
        a["Δ к %s [90 %%]" % b] = [ci(r["d_%s_pct" % b], r["lo90_%s" % b], r["hi90_%s" % b]) for _, r in tb.iterrows()]
    o = pd.DataFrame({"ряд": tb["series"]})
    for b in ("W5-G", "X1", "S-RCD", "K1", "K2", "K3"):
        o["Δ к %s [90 %%]" % b] = [ci(r["d_%s_pct" % b], r["lo90_%s" % b], r["hi90_%s" % b]) for _, r in tb.iterrows()]
    return [md(a, {c: "%s" for c in a}), "", "Δ к остальным базам (%s; интервал — стационарный бутстрап, блок 20, B = 10 000):" % LOSS, "", md(o, {c: "%s" for c in o}), ""]


def stat_row(st: pd.DataFrame, base: str) -> pd.Series:
    r = st[(st["kind"] == "main") & (st["base"] == base)]
    return r.iloc[0]


def hyp_lines(t: dict) -> list:
    st = t["stats"]
    out = ["| гипотеза | Δ, % | p DM | p Холма (N) | p SPA | вывод кодом (разд. 7.4) |", "|---|---|---|---|---|---|"]
    for h, b in (("H-IV1", "S-RCK"), ("H-IV2", "S-IVC"), ("H-IV3", "S-IVP")):
        r = stat_row(st, b)
        out.append("| %s: S-IV против %s | %s | %s | %s | %s | %s |" % (h, b, sgn(r["delta_pct"]), pv(r["p_dm"]), pv(r["p_holm_N"]), pv(r["p_spa_c"]), verdict(r["delta_pct"], r["p_holm_N"], r["p_spa_c"], b)))
    sh = t["dec"][t["dec"]["id"] == "показ"].set_index("condition")["value"]
    ex = ["| %s | %s |" % (c, sgn(float(sh[c]))) for c in ADD]
    return out + ["", "| добавочный эффект | значение |", "|---|---|"] + ex + [""]


def num(v) -> str:
    """Столбец value смешанный (числа и тексты как строки): число — 4 знака, текст («0: 40; 1: 35») — как есть."""
    try:
        x = float(v)
        return "%d" % x if x == int(x) else "%.4f" % x
    except (TypeError, ValueError):
        return str(v)


def dec_lines(t: dict) -> list:
    d = t["dec"].set_index("id").loc["IV-DEC"]
    sh = t["dec"][t["dec"]["id"] == "показ"]
    extra = ["- %s: %s" % (r["condition"], num(r["value"])) for _, r in sh.iterrows() if r["condition"] not in ADD]
    return ["**%s.** %s" % (d["value"], d["text"]), ""] + extra + [""]


def guard_lines(g: pd.DataFrame) -> list:
    L = ["Пороги разд. 7.2 (константы спецификации); «набор» — все пять условий:", "", "| набор | id | значение, % | порог | выполнено |", "|---|---|---|---|---|"]
    for _, r in g.iterrows():
        v = r["value"]
        L.append("| %s | %s | %s | %s | %s |" % (r["set"], r["id"], v if isinstance(v, str) and not v.replace(".", "").replace("-", "").isdigit() else "%+.4f" % float(v), r["threshold"], "да" if bool(r["passed"]) else "нет"))
    return L + [""]


def years_lines(y: pd.DataFrame) -> list:
    L = []
    for b in ("S-RCK", "S-IVC", "S-IVP"):
        p = y[(y["series"] == "S-IV") & (y["base"] == b) & y["kind"].isin(("period", "half"))]
        L += ["S-IV к %s: годы и половины (Σ вкладов = Δ с точностью 1e-12; %s):" % (b, LOSS), "", "| период | n | Δ, % | вклад, % |", "|---|---|---|---|"]
        L += ["| %s | %d | %s | %s |" % (r["period"], r["n"], sgn(r["delta_pct"]), sgn(r["contrib_pct"])) for _, r in p.iterrows()]
        L += ["| Σ вкладов (лет) = Δ | %d | %s | %s |" % (C.N_D, sgn(p["delta_total_pct"].iloc[0]), sgn(p[p["kind"] == "period"]["contrib_pct"].sum())), ""]
    return L


def slices_lines(y: pd.DataFrame) -> list:
    s = y[y["kind"] == "slice"]
    L = ["Срезы (строки `kind = slice` в `S_IV_YEARS.csv`: без 2022-02-24, без самого влиятельного дня, Δ_trim K = 22; база — оставшиеся даты):", "", "| ряд | база | срез | n | Δ, % |", "|---|---|---|---|---|"]
    return L + ["| %s | %s | %s | %d | %s |" % (r["series"], r["base"], r["period"], r["n"], sgn(r["delta_pct"])) for _, r in s.iterrows()] + [""]
