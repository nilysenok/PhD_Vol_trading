"""Проверка утечки круга 16, часть А (К19, Z29): прогноз на d не меняется при подмене всех rv со строк tp > d, признаков, рядов пула, закрытий и событий набора с датой известности > d, а также фактов, ещё не известных на d.

Подмена (`podmena16`): `krug15_g15.podmena15` (rv со строк tp > d ×3,7, признаки и ряды пула со строк date > d, закрытия > d ×1,9) плюс по фактам: сумма события набора ×3, если оно не известно на d ни по прежнему правилу, ни по Дс; рекомендованный размер ×3 и исход «утверждена» наоборот, если рекомендация/решение известны позже d;
дата известности решения собрания (Дс) позже d сдвинута на 30 суток; по событию на бумагу с рекомендацией d + 1 сутки и реестром d + 20 суток (в наборе и в фактах). Прогноз всех вариантов (Г7д, Г16д, Г16р, С16д, С16р, справочные и контроли) на строках date ≤ d обязан совпасть до 0.
Порядок: h5 (коэффициент ДК c по месяцам) → h22 с этим c, как в основном прогоне.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import div_fakty as DF, krug3_g3 as K3, krug7_g7 as G7, krug13_g13 as G13, krug15_g15 as G15, krug16_a as G, pravila_ds as DS
from . import div_dop as DD

DNEJ_SDVIG, DNEJ_FEJK = pd.Timedelta(days=30), pd.Timedelta(days=20)


def fejki(df: pd.DataFrame, d, n0: int) -> tuple:
    """Событие на бумагу: рекомендация d + 1 сутки, реестр d + 20 суток, сумма 0,05 — (набор: ticker, record_date, dps, announce_pit; факты: строки `div_fakty.STOLBCY`)."""
    tk, dd = sorted(df["ticker"].unique()), pd.Timestamp(d)
    raw = pd.DataFrame(dict(ticker=tk, record_date=dd + DNEJ_FEJK, dps=0.05, announce_pit=dd + pd.Timedelta(days=1)))
    S = pd.DataFrame([dict.fromkeys(DF.STOLBCY, None) | dict(ticker=t, record_date=dd + DNEJ_FEJK, dps_svod=0.05, dps=0.05, paket="fejk", raw_i=n0 + j, v_nabore=True, rek_podtv=True, sobr_podtv=False, rek_ok=True,
                                                             rek_izv=dd + pd.Timedelta(days=1), rek_dps=0.05, rek_reestr=dd + DNEJ_FEJK, rek_utv=True, sobr_ok=False, stary_izv=dd + pd.Timedelta(days=10)) for j, t in enumerate(tk)], columns=DF.STOLBCY)
    return raw, S.astype({c: bool for c in ("v_nabore", "rek_podtv", "sobr_podtv", "rek_ok", "sobr_ok", "rek_utv")})


def podmena16(df: pd.DataFrame, cols, ktx: dict, d) -> tuple:
    """Копии входов для проверки утечки (см. описание модуля): (лента, контекст с подменёнными набором, закрытиями и фактами)."""
    d2, k2 = G15.podmena15(df, cols, ktx, d)
    raw, S = ktx["raw"], ktx["S"].copy()
    Xa, Xb = (v["announce_pit"].to_numpy("datetime64[ns]") for v in (DD.izvestnost(raw), DS.izvestnost_ds(raw, S)))
    raw2 = raw.copy()
    raw2.loc[(Xa > d) & (Xb > d), "dps"] *= 3.0
    pozzhe_r = S["rek_ok"] & (S["rek_izv"] > d)
    pozzhe_s = S["sobr_ok"] & (S["sobr_izv"] > d)
    isx = S["rek_ok"] & (S["raw_i"] >= 0) & (Xb[S["raw_i"].clip(lower=0).to_numpy()] > d)  # исход события ещё не известен на d
    S.loc[pozzhe_r, "rek_dps"] = S.loc[pozzhe_r, "rek_dps"] * 3.0
    S.loc[isx, "rek_utv"] = ~S.loc[isx, "rek_utv"]
    S.loc[pozzhe_s, "sobr_izv"] = S.loc[pozzhe_s, "sobr_izv"] + DNEJ_SDVIG
    fr, fs = fejki(df, d, len(raw2))
    return d2, k2 | dict(raw=pd.concat([raw2, fr], ignore_index=True), S=pd.concat([S, fs], ignore_index=True))


def prognozy(dfs: dict, cols: dict, ktx: dict) -> dict:
    """Варианты h5, затем h22 с c слоя ДК горизонта h5: {h: результат `krug16_a.schitat_h`}."""
    r5 = G.schitat_h(5, dfs[5], cols[5], ktx)
    return {5: r5, 22: G.schitat_h(22, dfs[22], cols[22], ktx, r5["ctab"])}


def utechka(dfs: dict, cols: dict, ktx: dict, d) -> dict:
    """Макс. |Δ| прогнозов вариантов и составляющих на строках date ≤ d при подмене входов после d: должно быть 0; `aktiven_*` — слой действует на проверяемых строках (Дс: Г16д ≠ Г7д на h5; Др: слагаемое > 0 на h22), подмена меняет прогноз после d."""
    d = np.datetime64(pd.Timestamp(d))
    a = prognozy(dfs, cols, ktx)
    pert = {h: podmena16(dfs[h], cols[h], ktx, d) for h in dfs}
    k2 = pert[5][1]
    b = prognozy({h: pert[h][0] for h in dfs}, cols, k2)
    out = dict(utechka=0.0, aktiven_ds=0.0, aktiven_dr=0.0, aktiven_podmena=0.0)
    for h in dfs:
        ok = dfs[h]["date"].to_numpy("datetime64[ns]") <= d
        out["utechka"] = max(out["utechka"], G13.razlichie(a[h]["F"], b[h]["F"], ok), G13.razlichie(a[h]["ekstra"], b[h]["ekstra"], ok))
        out["aktiven_podmena"] = max(out["aktiven_podmena"], float(np.abs(a[h]["F"]["G16r"][~ok] - b[h]["F"]["G16r"][~ok]).max() > 0))
    F5 = a[5]["F"]
    ok22 = dfs[22]["date"].to_numpy("datetime64[ns]") <= d
    out["aktiven_ds"] = float(np.abs(F5["G16d"] / F5["G7d"] - 1).max() > 1e-6)  # Дс действует в окне (строки после d тоже: факты, не известные на d, подменены)
    out["aktiven_dr"] = float(a[22]["ekstra"]["dr_term"][ok22].max() > 0)
    return out


def srez(h: int, a: str, b: str) -> tuple:
    df, cols = K3.dannye(h, G7.pan7("full", h), G7.pan7("T2019", h), "full")
    return df[(df["date"] >= a) & (df["date"] <= b)].reset_index(drop=True), cols


def okno(d: str) -> tuple:
    """Ленты и пулы h5 и h22 окна даты проверки `d` (`krug16_a.DATY_UTECHKI`): ({h: лента}, {h: пул})."""
    a, b = G.DATY_UTECHKI[d]
    s = {h: srez(h, a, b) for h in (5, 22)}
    return {h: s[h][0] for h in s}, {h: s[h][1] for h in s}


def utechka_real() -> dict:
    """Настоящие ряды: все варианты на h5 и h22 в окнах вокруг 24.04.2019 (до гэпа MOEX 13.05.2019), 30.11.2022 (до гэпа LKOH 20.12.2022) и 29.12.2025; `aktiven_*` — слои и подмена действуют на проверяемых строках."""
    ktx, out = G.kontekst16(), {}
    for d in G.DATY_UTECHKI:
        r = utechka(*okno(d), ktx, d)
        out |= {f"cepochka_{d[:4]}": r["utechka"]} | {f"{k}_{d[:4]}": v for k, v in r.items() if k.startswith("aktiven")}
    return out
