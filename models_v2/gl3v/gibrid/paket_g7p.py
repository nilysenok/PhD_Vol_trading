"""Пакет Z14: цепочка Г7п = ДК(В4(ДВ(Э+(Д(пул))))) — сборка для вклада слоёв и компонент и для весов во времени; вся логика слоёв — `krug7_g7.cepochka7` (В4, ДК), `krug7_y2026.dannye_2026`
(пул 2026 года), `pravila_dk` (коэффициент c), `pravila_dv`, `krug5_g5`, `krug6_g6`; здесь только сборка. Правки общего кода нет.

Три ленты: `full` (2017–2025), `T2019` (история 2017–2018 + 2019) и `Y2026` — лента full + строки 05.01–03.02.2026 с пулом 2026 года (ряды со значениями во всех строках; опоры XGBoost нет),
на ней цепочка считается целиком (число «2017 – 03.02.2026» — на урезанном пуле для всего периода, не склейка).
Слои без одного (приращение М17 = М17 без слоя − М17 Г7п; плюс — слой помогает): Д — g² нигде не добавляется (ДВ и ДК пусты); Э+ → A2 — геометрическое среднее трёх закрытых вместо ансамбля; множитель выходных
(В2 и В4) — m ≡ 1 (c ДК оценивается заново); В4 → В2 — множитель В2 без априора; ДК → ДВ — g² без коэффициента на строках ДВ; ДВ — на строках гэпа в ячейках выходных g² не добавляется (ДК на остальных строках).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import krug3_g3 as K3, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G, krug7_y2026 as Y, paket_vesa as PV, pravila_dk as DK, pravila_dv as DV, pravila_p as PP

SLOI = ("Д", "Э+ → A2", "В2 и В4 (множитель выходных)", "В4 → В2", "ДК → ДВ", "ДВ (g² на строках ДВ)")
PERIODY = ("full", "T2019", "Y2026")


def dannye(h: int, per: str):
    """Строки и пул периода (панели круга 7): full, T2019 или Y2026 (пул 2026 года)."""
    full = G.pan7("full", h)
    if per == "Y2026":
        return Y.dannye_2026(h, full, G.pan7("Y2026", h))
    return K3.dannye(h, full, G.pan7("T2019", h), per)


def cepochka(df: pd.DataFrame, cols) -> tuple:
    """Г7п на строках df: (прогноз, результат `DV.pravila`, контекст слоёв, составляющие В4 и ДК)."""
    c = G6.kontekst(df)
    r = DV.pravila(G5.dd_df(df, cols), df, cols, bool((c["gap"] == 1).any()))
    f, ek = G.cepochka7(r["Eplus"], r["Eplus0"], c, 1, 1)
    return f, r, c, ek


def _a2(df: pd.DataFrame, cols) -> np.ndarray:
    return np.exp(np.log(df[list(PP.BAZA)].to_numpy(float)).mean(axis=1))


def bez_mnozhitelya(E, E0, c: dict) -> np.ndarray:
    """Г7п при m ≡ 1: на строках гэпа Э⁰ + c·g² (c — оценка по m·Э⁰ = Э⁰), на прочих Э."""
    k = DK.koefficienty(c["a"][1], c["a"][2], np.asarray(E0, float), c["g2"], c["a"][3], c["gap"] == 1)
    return DK.primenit(np.ones(len(E)), E, E0, c["g2"], c["gap"], k["c"])


def bez_dv(E, E0, c: dict, ek: dict) -> np.ndarray:
    """Г7п без g² на строках ДВ (гэп в ячейке выходных); m и c — те же, что в цепочке."""
    gap = np.where(DV.maska(c["gap"], c["yach"]), 0.0, c["gap"])
    return DK.primenit(ek["v_m"], E, E0, c["g2"], gap, ek["dk_c"])


def varianty_sloev(df: pd.DataFrame, cols, r: dict, c: dict, ek: dict) -> dict:
    """Цепочка без одного слоя: имя слоя (`SLOI`) → прогноз (см. заголовок модуля)."""
    E, E0 = np.asarray(r["Eplus"], float), np.asarray(r["Eplus0"], float)
    out = {"Э+ → A2": G.cepochka7(_a2(G5.dd_df(df, cols), cols), _a2(df, cols), c, 1, 1)[0], "В2 и В4 (множитель выходных)": bez_mnozhitelya(E, E0, c),
           "В4 → В2": G.cepochka7(E, E0, c, 1, 0)[0], "ДК → ДВ": G.cepochka7(E, E0, c, 0, 1)[0], "ДВ (g² на строках ДВ)": bez_dv(E, E0, c, ek)}
    d0 = df.assign(div_s_gap_tp=0.0, div_s_g2=0.0)
    r0 = DV.pravila(d0, d0, cols, False)
    out["Д"] = G.cepochka7(r0["Eplus"], r0["Eplus0"], G6.kontekst(d0), 1, 1)[0]
    return out


def mnozhiteli(df: pd.DataFrame, c: dict, r: dict, ek: dict) -> pd.DataFrame:
    """Множитель выходных сессий В4 и В2, априор В4 по месяцам и ячейкам; коэффициент c слагаемого g² (ДК) по месяцам: klyuch, imya, komponenta, znachenie, n."""
    a = PV.mnozhiteli_v4_mesyacy(df["date"], ek["v_yach"], dict(m_v4=ek["v_m"], m_v2=ek["v_mv2"], apriori_v4=ek["v_a"]))
    k = DK.koefficienty(c["a"][1], c["a"][2], ek["v_m"] * np.asarray(r["Eplus0"], float), c["g2"], c["a"][3], c["gap"] == 1)["mesyacy"]
    rows = [dict(klyuch=x.d0.strftime("%Y-%m"), imya="ДК: коэффициент c", komponenta=nm, znachenie=float(v), n=int(x.n_izvestnyh))
            for x in k.itertuples() for nm, v in (("c (после стягивания)", x.c), ("ĉ (оценка до стягивания)", x.c_hat))]
    return pd.concat([a, pd.DataFrame(rows)], ignore_index=True)
