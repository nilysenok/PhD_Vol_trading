"""HARJ-ITOG2: устойчивость и сравнение версий в периоде до 03.02.2026 (рядом с таблицами до 2025). Без бутстрапа: в периоде до 03.02.2026 число дат на горизонтах разное (2026 год — 26 / 22 / 5 дат прогноза), реплики не парные.
Исключения — как в `i2_ustojch`: без каждого года (2017–2025 и 2026 — «без 2026» равно периоду до 2025), без каждой бумаги (среднее 16 бумаг периода); тест 2019 при исключении года не меняется, при исключении бумаги — по тем же 16 бумагам."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.harj_itog import it_metr as IM

from . import i2_metr as M, i2_period as P, i2_sravn_dann as Sd, i2_spec as S, i2_ustojch as U

H = S.HORIZONS


def exclusions_b(Zf: dict, Zt: dict, Z26: dict, flt: str) -> tuple:
    """(без года, без бумаги) в периоде до 03.02.2026 строки `flt`: М17 full ×3 (период), тест 2019 ×3, отклонения и D."""
    Fb = {h: U.pick(P.frame_b(Zf[h], Z26[h]), flt) for h in H}
    Tr = {h: U.pick(Zt[h], flt) for h in H}
    L = {h: M.loss_table(Fb[h], years=P.YEARS_B) for h in H}
    wy, wt = {h: IM.without_year(L[h], P.YEARS_B) for h in H}, {h: IM.without_ticker(L[h], P.YEARS_B) for h in H}
    T0 = {h: M.m17(Tr[h], years=[S.TEST_YEAR]) for h in H}
    Tt = {h: M.per_ticker(Tr[h], years=[S.TEST_YEAR]) for h in H}
    years = [U.case_row(flt, "год", str(y), {h: wy[h][y] for h in H}, T0) for y in P.YEARS_B]
    tick = [U.case_row(flt, "бумага", t, {h: wt[h][t] for h in H}, {h: float(Tt[h].drop(t).mean()) for h in H}) for t in S.TICKERS]
    return pd.DataFrame(years), pd.DataFrame(tick)


def filters(Zf: dict, Z26: dict) -> tuple:
    """Строки устойчивости: «с фильтром» и, если в рядах full и 2026 есть `f_nof`, «без фильтра»."""
    both = all("f_nof" in Zf[h].columns and "f_nof" in Z26[h].columns for h in H)
    return S.FILTERS if both else S.FILTERS[:1]


def ustojch_table(Zf: dict, Zt: dict, Z26: dict) -> pd.DataFrame:
    """Период до 03.02.2026: оба вида исключений в одной таблице (столбец `вид`); D — по шести числам: М17 full периода и тест 2019."""
    parts = []
    for flt in filters(Zf, Z26):
        parts += list(exclusions_b(Zf, Zt, Z26, flt))
    return pd.concat(parts, ignore_index=True)


def counts_b(d: pd.DataFrame) -> pd.DataFrame:
    """Сколько исключений оставляют D не выше 2 / 3 / 5 %: по фильтру и виду."""
    rows = [{"фильтр": f, "исключения": k, **U.le_counts(g["D_%"])} for (f, k), g in d.groupby(["фильтр", "вид"], sort=False)]
    return pd.DataFrame(rows)


def sravnenie_table(V: dict, Zbase: dict, Zb26: dict, V26: dict) -> pd.DataFrame:
    """Версии сравнения в двух периодах: М17 full до 2025 и до 03.02.2026, тест 2019 (если есть), D и планка блока 8. `V26` — {ключ версии: ряды 2026} (нет — период до 03.02.2026 не считался: версия без якоря 2026).
    Базовая — первой."""
    rows = [_vrow(S.SEL_ID, "базовая", Zbase, Zb26)]
    for key, v in V.items():
        vid, _, role = v["meta"]
        rows.append(_vrow(vid, role, v["Z"], V26.get(key)))
    return pd.DataFrame(rows)


def _vrow(vid: str, role: str, Z: dict, z26) -> dict:
    Zf = {h: Z[("full", h)] for h in H}
    has_t = ("test", H[0]) in Z
    T = {h: M.m17(Z[("test", h)], years=[S.TEST_YEAR]) for h in H} if has_t else None
    FA = {h: M.m17(Zf[h]) for h in H}
    FB = {h: M.m17(P.frame_b(Zf[h], z26[h]), years=P.YEARS_B) for h in H} if z26 else None
    dev = lambda F: S.deviations(F, T) if T else {("F", h): 100.0 * (F[h] / S.FULL_GOAL[h] - 1.0) for h in H}  # noqa: E731
    dist = lambda F: S.dist(F, T) if T else max(abs(v) for v in dev(F).values())  # noqa: E731
    r = {"id": vid, "роль": role, "основа_D": "шесть чисел" if T else "три числа full"}
    for tag, F in (("до_2025", FA), ("до_03.02.2026", FB)):
        for h in H:
            r[f"F{h}_{tag}"] = F[h] if F else np.nan
            r[f"откл_F{h}_{tag}_%"] = dev(F)[("F", h)] if F else np.nan
        d = dist(F) if F else np.nan
        r[f"D_{tag}_%"], r[f"планка_{tag}"] = d, ("нет" if P.plank(d) is None else P.plank(d)) if F else "—"
    for h in H:
        r[f"T{h}"] = T[h] if T else np.nan
    return r


def versions_2026(V: dict, panel: pd.DataFrame = None) -> dict:
    """{ключ: ряды 2026} для версий-клеток (K5.k1-N-W6, K9.B60-W55, K10.Jlag-625, K5.k1-W6) движком `harj_pod`; K3.S1 (логарифмы, ряды готовые) и точные версии (готовые ряды) — без якоря 2026."""
    from . import i2_g26 as G26  # noqa: PLC0415

    out = {}
    for key, _, _, _, src, n in Sd.VERSIONS:
        if src == "cell" and key in V:
            out[key] = G26.engine(Sd.cell_of(n, key), panel)
    return out
