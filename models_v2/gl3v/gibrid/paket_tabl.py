"""Пакет Z11: таблицы PO_GODAM, PO_BUMAGAM, POPARNO, TABL_3_5…TABL_3_8 из срезов `paket_dannye.vse_sreza`.

Периоды: `full` — 2017–2025 (год даты прогноза), `full2026` — 2017 – 03.02.2026 (строки Y2026 05.01–03.02.2026 дописаны), `T2019` — тест 2019 (обучение 2014–2017, валидация 2018).
Ряда цепочки на 2026 год нет — гибрид в `full2026` пуст, пометка «ждёт круга 7»; XGBoost в 2026 году рядов нет — пуст там же.
Соответствие образцу `tab3` (нумерация блока Ж-314; в docx на единицу выше: 3.5 → 3.6 …): 3.5 — тест 2019 (М17, RMSE, MAE по моделям), 3.6 — М17 full, 3.7 — попарные DM, 3.8 — QLIKE, RMSE, MAE full.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import paket_dannye as PD, paket_metr as PM

KR = {"Гибрид": "gibrid", "HAR-J": "harj", "XGBoost": "xgb", "LightGBM": "lgbm", "опора XGBoost": "opora", "HAR-C": "harc", "GRU": "gru", "LSTM": "lstm"}
ZAKR = ("Гибрид", "HAR-J", "XGBoost", "LightGBM")
IMYA_PERIODA = {"full": "2017–2025", "full2026": "2017–03.02.2026", "T2019": "тест 2019", "full_bez2022": "2017–2025 без 2022"}
JDET = "ждёт круга 7"


def pometka(P: pd.DataFrame, per: str) -> str:
    return JDET if per == "full2026" and not P["f_gib"].notna().all() else ""


def po_godam(D: dict) -> pd.DataFrame:
    """М17 по годам: гибрид и три закрытые компоненты; вклад года в М17 окна и его доля (Σ долей = 1). Строка `итого` — М17 окна."""
    rows = []
    for per in ("full", "full2026", "T2019"):
        for h in PD.GOR:
            P, god = D[(per, h)], PD.okno_perioda(per)
            mod = PD.modeli(h)
            t = {m: (PM.po_godam(P, mod[m], god) if PD.est(P, mod[m]) else None) for m in ZAKR}
            for y in sorted({int(y) for v in t.values() if v is not None for y in v["god"]} | {"итого"}, key=str):
                r = dict(period=per, h=h, god=str(y), pometka=pometka(P, per))
                for m, v in t.items():
                    k = KR[m]
                    if v is None:
                        r |= {f"m17_{k}": np.nan, f"vklad_{k}": np.nan, f"dolya_{k}": np.nan}
                    elif y == "итого":
                        r |= {f"m17_{k}": float(v["m17_okna"].iloc[0]), f"vklad_{k}": float(v["vklad"].sum()), f"dolya_{k}": float(v["dolya"].sum())}
                    else:
                        x = v[v["god"] == y].iloc[0]
                        r |= {f"m17_{k}": float(x["m17_goda"]), f"vklad_{k}": float(x["vklad"]), f"dolya_{k}": float(x["dolya"])}
                rows.append(r)
    return pd.DataFrame(rows)


def po_bumagam(D: dict) -> pd.DataFrame:
    """Средний QLIKE по 17 бумагам: гибрид, три компоненты и лучшие ряды пула; кто первый по бумаге; строки `m17` (среднее по бумагам) и числа бумаг, где ряд первый."""
    rows = []
    for per in ("full", "full2026", "T2019"):
        for h in PD.GOR:
            P, god = D[(per, h)], PD.okno_perioda(per)
            mod = {m: c for m, c in PD.modeli(h).items() if m in KR}
            q = {m: PM.po_bumagam(P, c, god) for m, c in mod.items() if PD.est(P, c)}
            tick = sorted(P["ticker"].unique())
            cm = {m: v for m, v in q.items() if m in ZAKR}
            for t in tick:
                r = dict(period=per, h=h, vid="bumaga", bumaga=t, pometka=pometka(P, per)) | {f"qlike_{KR[m]}": q[m][t] if m in q else np.nan for m in KR}
                r |= dict(pervyj_4=min(cm, key=lambda m: cm[m][t]), pervyj_vse=min(q, key=lambda m: q[m][t]))
                rows.append(r)
            sub = pd.DataFrame([x for x in rows if x["period"] == per and x["h"] == h and x["vid"] == "bumaga"])
            rows.append(dict(period=per, h=h, vid="m17", bumaga="среднее по бумагам", pometka=pometka(P, per)) | {f"qlike_{KR[m]}": float(q[m].mean()) if m in q else np.nan for m in KR})
            for nm, kol in (("chislo_pervyj_4", "pervyj_4"), ("chislo_pervyj_vse", "pervyj_vse")):
                rows.append(dict(period=per, h=h, vid=nm, bumaga="число бумаг, где ряд первый", pometka=pometka(P, per)) | {f"qlike_{KR[m]}": int((sub[kol] == m).sum()) if m in q else np.nan for m in KR})
    return pd.DataFrame(rows)


def poparno(D: dict) -> pd.DataFrame:
    """Попарные DM гибрида с тремя закрытыми и с лучшими рядами пула: full, full без 2022, тест 2019; три горизонта; Холм внутри горизонта."""
    rows = []
    for per, src in (("full", "full"), ("full_bez2022", "full"), ("T2019", "T2019")):
        for h in PD.GOR:
            mod = PD.modeli(h)
            protiv = {m: mod[m] for m in ("HAR-J", "XGBoost", "LightGBM", *[n for n, _ in PD.PUL_LUCHSHIE])}
            rows += PM.poparno(D[(src, h)], h, per, protiv)
    df = pd.DataFrame(rows)
    return PM.holm_vnutri(df)


def _kolonki(prefix: str) -> list:
    return [f"{prefix} h={h}" for h in PD.GOR]


def _met(D: dict, per: str, m: str) -> dict:
    """{h: metriki} модели `m` на срезе `per`."""
    return {h: PM.metriki(D[(per, h)], PD.modeli(h)[m] if m in PD.modeli(h) else "f_net", PD.okno_perioda(per)) for h in PD.GOR}


def _stroka_modeli(D: dict, per: str, m: str) -> dict:
    mt = _met(D, per, m)
    r = dict(period=IMYA_PERIODA[per], model=m)
    for nm, k in (("QLIKE", "qlike"), ("RMSE ×10⁴", "rmse"), ("MAE ×10⁴", "mae")):
        for h in PD.GOR:
            r[f"{nm} h={h}"] = np.nan if mt[h][k] is None else mt[h][k]
    for h in PD.GOR:
        r[f"n h={h}"] = mt[h]["n"]
    nul = [h for h in PD.GOR if mt[h]["qlike"] is None]
    r["pometka"] = (JDET if m == "Гибрид" and per == "full2026" else "ряда в панели нет") if nul else ""
    return r


MODELI_35 = ("Гибрид", "LightGBM", "XGBoost", "HAR-J", "LSTM", "GRU", "GJR-GARCH", "HAR-J (точная)", "опора XGBoost", "HAR-C")


def tabl_3_5(D: dict) -> pd.DataFrame:
    """Образец `t35`: тест 2019, М17 (QLIKE), RMSE и MAE ×10⁴ по моделям и горизонтам; GJR-GARCH — рядов в панели нет."""
    return pd.DataFrame([_stroka_modeli(D, "T2019", m) for m in MODELI_35])


def tabl_3_6(D: dict) -> pd.DataFrame:
    """Образец `t36`: М17 full (2017–2025) и по 03.02.2026, с RMSE и MAE ×10⁴."""
    return pd.DataFrame([_stroka_modeli(D, per, m) for per in ("full", "full2026") for m in MODELI_35])


def tabl_3_7(P: pd.DataFrame) -> pd.DataFrame:
    """Образец `t37`: попарные DM гибрида (из POPARNO): Δ М17 (ряд − гибрид; плюс — гибрид лучше), DM (HLN), p односторонний («гибрид лучше»), p двусторонний, Холм."""
    c = ["period", "protiv", "h", "raznost", "dm_hln", "p1", "p2", "p1_holm3", "p2_holm3", "p1_holm", "T"]
    d = P[c].copy()
    d["period"] = d["period"].map(IMYA_PERIODA)
    return d.rename(columns={"protiv": "гибрид против", "raznost": "Δ М17 (ряд − гибрид)", "dm_hln": "DM (HLN)", "p1": "p одност.", "p2": "p двуст.",
                             "p1_holm3": "p одност. Холм (3 компоненты)", "p2_holm3": "p двуст. Холм (3 компоненты)", "p1_holm": "p одност. Холм (все пары горизонта)"})


def tabl_3_8(D: dict) -> pd.DataFrame:
    """Образец `t38`: строки «метрика модель», столбцы h = 1, 5, 22 дня; QLIKE (М17), RMSE и MAE ×10⁴; четыре модели; оба периода."""
    rows = []
    for per in ("full", "full2026"):
        mt = {m: _met(D, per, m) for m in ZAKR}
        for nm, k in (("QLIKE", "qlike"), ("RMSE ×10⁴", "rmse"), ("MAE ×10⁴", "mae")):
            for m in ZAKR:
                rows.append(dict(period=IMYA_PERIODA[per], stroka=f"{nm} {m}") | {f"h = {h} день": (np.nan if mt[m][h][k] is None else mt[m][h][k]) for h in PD.GOR}
                            | dict(pometka=JDET if m == "Гибрид" and per == "full2026" and mt[m][1]["qlike"] is None else ""))
    return pd.DataFrame(rows)
