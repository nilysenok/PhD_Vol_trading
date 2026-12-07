"""Лист ИТ-Л1: расчёт всех чисел сравнения с HAR-J K14 (`compute`) — чтение рядов (`st37_data`) и чистые расчёты (`st37_dm`); новых пар не открывается (`st37_data.check_opened`).

Результат `res = compute()` (словарь, всё нужное для таблиц `st37_tabl`):
  shas      {имя: sha256} входов;   version {h: строка VYBOR_K11.csv};   holm {окно: {h: (p_nw, p_nw_holm, p_proekt, p_proekt_holm)}} — Холм по трём горизонтам;
  per_h     {h: `horizon(h)`}: info {код: (ступень, форма, пояснение)}; sravn {окно: evaluate версии против K14} — окна full, bez2022, 2019 (общий прогон), fullB (чтение Б), t19sep (2019 против
            отдельного прогона HAR-J); m17 {код: {окно: М17}}; k14pct {код: {окно: % к K14}}; shagi — evaluate по шагам вклада; godam — по годам (v, o, k); tikery — по бумагам; n_rows.
Коды рядов: k = HAR-J K14; o = опора без деревьев в форме версии; ob = опора в лучшей по dev форме; v = версия; b25 = опора + 0,25 поправки своей бумаги (лучшая по dev форма); old = версия X-025; st = старая опора честно.
"""
from __future__ import annotations

import pandas as pd

from models_v2.gl3v.xgbtik import sravn_core as C, st37_data as DT, st37_dm as D

WIN_A = D.WINDOWS  # full, bez2022, 2019
ALL_WIN = D.WINDOWS + ("dev",)


def series_map(h: int, v: dict, extra: dict) -> tuple:
    """({код: ряд чтения А}, {код: (ступень, форма, пояснение)}) для горизонта h: версия — из `VYBOR_K11.csv`, форма опор и справок — лучшая по dev среди открытых."""
    s, info = {}, {}
    s["k"], info["k"] = DT.k14_series(h), ("HAR-J K14", "", "база сравнения")
    fo = DT.best_dev_form(DT.OPORA, h)
    s["o"], info["o"] = DT.stage_series(DT.OPORA, h, v["forma"]), (DT.OPORA, v["forma"], "опора без деревьев, форма версии")
    if fo != v["forma"]:
        s["ob"], info["ob"] = DT.stage_series(DT.OPORA, h, fo), (DT.OPORA, fo, "опора без деревьев, лучшая по dev форма")
    s["v"], info["v"] = DT.stage_series(v["stupen"], h, v["forma"]), (v["stupen"], v["forma"], "версия (с деревьями)")
    fb = DT.best_dev_form(DT.OPORA_B25, h)
    s["b25"], info["b25"] = DT.stage_series(DT.OPORA_B25, h, fb), (DT.OPORA_B25, fb, "опора + 0,25 поправки своей бумаги, лучшая по dev форма")
    so, fo_old = DT.OLD[h]
    s["old"], info["old"] = DT.old_series(so, h, fo_old, extra), (so, fo_old, "версия X-025 (старая опора, деревья)")
    fs = DT.best_dev_form(DT.STARAYA_OPORA, h)
    s["st"], info["st"] = DT.stage_series(DT.STARAYA_OPORA, h, fs), (DT.STARAYA_OPORA, fs, "старая опора честно, без деревьев, лучшая по dev форма")
    return s, info


def chain_names(W: pd.DataFrame) -> list:
    """Цепочки вклада: K14 > опора (форма версии) > версия; при другой лучшей по dev форме опоры — K14 > опора* > версия."""
    ch = [["k", "o", "v"]]
    if "loss_ob" in W:
        ch.append(["k", "ob", "v"])
    return ch


def horizon(h: int, v: dict, extra: dict) -> dict:
    """Все числа горизонта h; ряды, не совпавшие по строкам с K14, — отказ."""
    s, info = series_map(h, v, extra)
    W = D.wide(s)
    if len(W) != len(s["k"]):
        raise D.Refusal(f"h{h}: общих строк {len(W)}, у K14 {len(s['k'])}")
    sr = {w: D.evaluate(W, "v", "k", h, w) for w in WIN_A}
    sr["fullB"] = D.evaluate(W[W["tdate"] <= C.CUT_FULL], "v", "k", h, "full")
    t19 = D.wide({"v": s["v"], "k": DT.k14_series(h, "T2019")})
    sr["t19sep"] = D.evaluate(t19, "v", "k", h, "2019")
    names = [k for k in info if k != "k"]
    m17 = {k: D.metrics(W, k) for k in info}
    k14pct = {k: {w: 100.0 * (m17[k][w] / m17["k"][w] - 1.0) for w in ALL_WIN} for k in names}
    shagi = []
    for ch in chain_names(W):
        for b, a in zip(ch, ch[1:]):
            shagi += [dict(D.evaluate(W, a, b, h, w), shag=f"{b}>{a}", a=a, b=b) for w in WIN_A]
    for k in ("b25", "old", "st"):
        shagi += [dict(D.evaluate(W, k, "k", h, w), shag=f"k>{k}", a=k, b="k") for w in WIN_A]
    god = D.by_year(W, ["v", "o", "k"])
    return {"info": info, "sravn": sr, "m17": m17, "k14pct": k14pct, "shagi": shagi, "godam": god, "tikery": D.by_ticker(W, "v", "k"), "n_rows": len(W)}


def holm_table(per_h: dict) -> dict:
    """{окно: {h: (p_nw, p_nw_holm, p_proekt, p_proekt_holm)}}: поправка Холма по трём горизонтам каждого окна (full, bez2022, 2019)."""
    out = {}
    for w in WIN_A:
        a = C.holm_family([per_h[h]["sravn"][w]["p_nw"] for h in DT.HS])
        b = C.holm_family([per_h[h]["sravn"][w]["p_proekt"] for h in DT.HS])
        out[w] = {h: (per_h[h]["sravn"][w]["p_nw"], a[i], per_h[h]["sravn"][w]["p_proekt"], b[i]) for i, h in enumerate(DT.HS)}
    return out


def compute() -> dict:
    """Читает входы и считает всё; сверяет М17 версии и K14 с `VYBOR_K11.csv` и README ряда до 6 знаков (расхождение — отказ)."""
    DT.prepare()
    vyb = DT.vybor()
    extra = DT.old_extra()
    per_h = {h: horizon(h, vyb[h], extra) for h in DT.HS}
    for h in DT.HS:
        m = per_h[h]["m17"]
        want = {"full": vyb[h]["M17_full_A"], "2019": vyb[h]["M17_2019"], "dev": vyb[h]["M17_dev"]}
        for w, x in want.items():
            if round(m["v"][w], 6) != round(x, 6):
                raise D.Refusal(f"h{h}: М17 версии {w} {m['v'][w]:.6f} не совпал с VYBOR_K11.csv {x:.6f}")
        if round(m["k"]["full"], 6) != DT.K14_M17[h]:
            raise D.Refusal(f"h{h}: М17 K14 {m['k']['full']:.6f} не совпал с README ряда {DT.K14_M17[h]:.6f}")
    return {"shas": DT.input_shas(), "version": vyb, "per_h": per_h, "holm": holm_table(per_h)}
