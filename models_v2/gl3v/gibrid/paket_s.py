"""Пакет Z26: цепочка С (страховочная; кандидат к решению владельца, не принятая цепочка) — сборка для вклада слоёв и компонент и для параметров слоёв во времени.

Статус дословно: «кандидат С: отступление от правила принятия (по горизонтам), состав — отбор по full и тесту 2019; ждёт владельца» (`cepochka_s.STATUS_S`).
Цепочка С = Г7д + набор слоёв по горизонтам, выбранный правилом С круга 15: h1 — Лп; h5 — Лп; h22 — Рс и Лп. Порядок (`cepochka_s.cepochka15`): ансамбль → Рс → слои выходных сессий и дивидендное
слагаемое (В4, ДК) → Лп последним. Слои — `pravila_rs.sloj_rs` (Рс), `pravila_lp.mnozhiteli_lp` (Лп), ядро — `krug7_g7.cepochka7`; здесь только сборка, правки общего кода и кода кругов нет.
Слои без одного (приращение М17 = М17 без слоя − М17 цепочки; плюс — слой помогает): слои Г7п (`paket_g7p.SLOI`) — цепочка С пересчитывается без слоя, Рс и Лп переоцениваются на новом входе;
«Лп» и «Рс» — цепочка без этого слоя (Рс на h1 и h5 в цепочку не входит). Без закрытой компоненты (`paket_vklad.bez_bazy`) s² слоя Рс считается по оставшимся закрытым.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import cepochka_s as CS, krug5_g5 as G5, krug6_g6 as G6, krug7_g7 as G, paket_g7p as P7, pravila_dv as DV, pravila_lp as LP, pravila_rs as PS

STATUS = CS.STATUS_S
SOSTAV = {1: ("Lp",), 5: ("Lp",), 22: ("Rs", "Lp")}  # выбор правила С круга 15 (`krug_15/SOCHETANIYA.csv`, столбец `vybrano`); тест сверяет
SLOI = (*P7.SLOI, "Лп", "Рс")
RUS = {"Rs": "Рс", "Lp": "Лп"}


def yadro_osnova(E, E0, c: dict) -> tuple:
    return G.cepochka7(E, E0, c, 1, 1)


def sloi_s(E, E0, c: dict, s2, sost: tuple, yadro=yadro_osnova, term=None) -> tuple:
    """Цепочка С на входе (Э, Э⁰) с составом `sost`: Рс (если в составе) → ядро `yadro(E, E0, c) -> (прогноз, составляющие)` → [слагаемое `term` (Др, круг 18: прибавляется к прогнозу ядра до Лп)] → Лп.
    Возвращает (прогноз, составляющие: `rs_g` — γ по строкам, `lp_m` — множитель Лп, `E_rs`, `E0_rs` — вход ядра, `f_do_lp` — прогноз перед Лп (со слагаемым), `v_*`, `dk_c` — составляющие ядра)."""
    tid, date, tp, rv = c["a"]
    ex = {}
    if "Rs" in sost:
        L = PS.sloj_rs(date, tp, rv, tid, E, E0, s2)
        E, E0, ex = L["E"], L["E0"], dict(rs_g=L["gamma_row"])
    f, e = yadro(E, E0, c)
    f = f if term is None else f + np.asarray(term, float)
    ex = ex | e | dict(E_rs=np.asarray(E, float), E0_rs=np.asarray(E0, float), f_do_lp=f)
    if "Lp" in sost:
        m = LP.mnozhiteli_lp(date, tp, rv, f, 0)["m"]
        f, ex = f * m, ex | dict(lp_m=m)
    return f, ex


def cepochka(df: pd.DataFrame, cols, h: int, term=None) -> tuple:
    """Цепочка С горизонта h на строках df (лента Г7д или Г18д): (прогноз, результат `DV.pravila`, контекст слоёв, составляющие); `term` — слагаемое Др (С18р) до Лп."""
    c = G6.kontekst(df)
    r = DV.pravila(G5.dd_df(df, cols), df, cols, bool((c["gap"] == 1).any()))
    f, ex = sloi_s(r["Eplus"], r["Eplus0"], c, PS.s2_ryada(df), SOSTAV[h], term=term)
    return f, r, c, ex


def yadra() -> dict:
    """Ядра цепочки без слоя Г7п: имя слоя → `yadro(E, E0, c)` (те же варианты, что `paket_g7p.varianty_sloev`)."""
    return {"В2 и В4 (множитель выходных)": lambda E, E0, c: (P7.bez_mnozhitelya(E, E0, c), {}),
            "В4 → В2": lambda E, E0, c: G.cepochka7(E, E0, c, 1, 0), "ДК → ДВ": lambda E, E0, c: G.cepochka7(E, E0, c, 0, 1),
            "ДВ (g² на строках ДВ)": lambda E, E0, c: (P7.bez_dv(E, E0, c, G.cepochka7(E, E0, c, 1, 1)[1]), {})}


def varianty_sloev(df: pd.DataFrame, cols, f, r: dict, c: dict, ek: dict, h: int, term=None) -> dict:
    """Цепочка С горизонта h без одного слоя: имя слоя (`SLOI`) → прогноз; `term` — слагаемое Др (С18р) остаётся прежним во всех вариантах."""
    sost, s2 = SOSTAV[h], PS.s2_ryada(df)
    E, E0 = np.asarray(r["Eplus"], float), np.asarray(r["Eplus0"], float)
    out = {k: sloi_s(E, E0, c, s2, sost, y, term)[0] for k, y in yadra().items()}
    out["Э+ → A2"] = sloi_s(P7._a2(G5.dd_df(df, cols), cols), P7._a2(df, cols), c, s2, sost, term=term)[0]
    d0 = df.assign(div_s_gap_tp=0.0, div_s_g2=0.0)
    r0 = DV.pravila(d0, d0, cols, False)
    out["Д"] = sloi_s(r0["Eplus"], r0["Eplus0"], G6.kontekst(d0), PS.s2_ryada(d0), sost, term=term)[0]
    for sl, k in (("Лп", "Lp"), ("Рс", "Rs")):
        out[sl] = sloi_s(E, E0, c, s2, tuple(x for x in sost if x != k), term=term)[0]
    return {k: out[k] for k in SLOI}


def ne_vhodit(h: int) -> tuple:
    """Слои вклада, которых в цепочке С на горизонте h нет (строка таблицы — приращение 0 с пометкой)."""
    return tuple(RUS[k] for k in RUS if k not in SOSTAV[h])


def mnozhiteli(df: pd.DataFrame, c: dict, r: dict, ek: dict, h: int) -> pd.DataFrame:
    """Параметры слоёв по месяцам: множители выходных В4 и В2, априор В4, коэффициент c ДК (на входе после Рс — `paket_g7p.mnozhiteli`); множитель Лп (среднее и максимум по строкам месяца)
    и коэффициент γ слоя Рс (по месяцам): klyuch, imya, komponenta, znachenie, n."""
    a = P7.mnozhiteli(df, c, dict(r, Eplus0=ek["E0_rs"]), ek)
    mes = pd.DatetimeIndex(df["date"]).strftime("%Y-%m")
    rows = []
    for kl, imya, nm, agg in (("lp_m", "Лп: множитель", "множитель Лп (среднее по строкам месяца)", "mean"), ("lp_m", "Лп: множитель", "множитель Лп (максимум по строкам месяца)", "max"),
                              ("rs_g", "Рс: коэффициент γ", "γ слоя Рс (множитель exp(γ·(s² − s̄²)))", "mean")):
        if kl in ek:
            g = pd.Series(np.asarray(ek[kl], float)).groupby(mes).agg([agg, "size"])
            rows += [dict(klyuch=k, imya=imya, komponenta=nm, znachenie=float(x[agg]), n=int(x["size"])) for k, x in g.iterrows()]
    return pd.concat([a, pd.DataFrame(rows)], ignore_index=True)
