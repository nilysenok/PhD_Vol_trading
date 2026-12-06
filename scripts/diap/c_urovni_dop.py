"""Ц11г: уровни S5 других семейств и периодов, объём того же времени дня (C_KONTRAKT_DOP3.md, разделы 2 и 3).

matrica_urovnej(bary, op) -> (баров, 7): S3, S2, S1, P, R1, R2, R3. H, L, C — предыдущего периода бумаги (день; неделя ISO;
календарный месяц), постоянны внутри текущего периода, по данным строго раньше него. `klass` + `den`: S2…R2 — из столбцов
`rynok` побитно. Столбцов в `rynok` модуль не добавляет. `bary` — бары одной бумаги по возрастанию `vremya`.
obem_sr_vremya(bary, dnej) — среднее объёмов баров того же времени за `dnej` предыдущих дней бумаги (нет — NaN).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAZVANIYA = ("S3", "S2", "S1", "P", "R1", "R2", "R3")  # порядок столбцов матрицы
VIDY = ("klass", "fibo", "kamarilya", "vudi")
PERIODY = ("den", "ned", "mes")
_NS_V_DNE = 86_400_000_000_000


def _den(bary):
    if "den" in bary.columns:
        return pd.DatetimeIndex(bary["den"])
    return pd.DatetimeIndex(bary["vremya"]).normalize()


def hlc_proshlogo(bary, period):
    """H, L, C предыдущего периода бумаги для каждого бара (первый период — NaN)."""
    den = _den(bary)
    if period == "den":
        kl = den.values.astype("datetime64[ns]").astype(np.int64)
    elif period == "ned":
        kl = den.values.astype("datetime64[ns]").astype(np.int64) - den.dayofweek.to_numpy().astype(np.int64) * _NS_V_DNE
    elif period == "mes":
        kl = (den.year * 12 + den.month).to_numpy().astype(np.int64)
    else:
        raise ValueError(f"urovni_period: {period!r} не из {list(PERIODY)}")
    _, obr = np.unique(kl, return_inverse=True)
    t = pd.DataFrame({"k": obr, "h": bary["high"].to_numpy(np.float64), "l": bary["low"].to_numpy(np.float64),
                      "c": bary["close"].to_numpy(np.float64)})
    g = t.groupby("k", sort=True).agg(h=("h", "max"), l=("l", "min"), c=("c", "last")).shift(1)
    return tuple(g[x].to_numpy(np.float64)[obr] for x in ("h", "l", "c"))


def _po_klassike(H, L, P):
    """S3, S2, S1, R1, R2, R3 по формулам классики от P."""
    return {"S3": L - 2.0 * (H - P), "S2": P - (H - L), "S1": 2.0 * P - H,
            "R1": 2.0 * P - L, "R2": P + (H - L), "R3": H + 2.0 * (P - L)}


def matrica_urovnej(bary, op):
    """Семь уровней по `urovni_vid` и `urovni_period` описания op (умолчания — klass и den)."""
    vid, period = op.get("urovni_vid", "klass"), op.get("urovni_period", "den")
    if vid not in VIDY:
        raise ValueError(f"urovni_vid: {vid!r} не из {list(VIDY)}")
    H, L, C = hlc_proshlogo(bary, period)
    with np.errstate(invalid="ignore"):
        if vid == "klass":
            P = (H + L + C) / 3.0
            u = _po_klassike(H, L, P)
        elif vid == "vudi":
            P = (H + L + 2.0 * C) / 4.0
            u = _po_klassike(H, L, P)
        elif vid == "fibo":
            P, d = (H + L + C) / 3.0, H - L
            u = {f"{s}{i}": P + z * k * d for i, k in ((1, 0.382), (2, 0.618), (3, 1.0)) for s, z in (("R", 1), ("S", -1))}
        else:  # kamarilya: P = C
            P, d = C, H - L
            u = {f"{s}{i}": C + z * 1.1 * d / q for i, q in ((1, 12.0), (2, 6.0), (3, 4.0)) for s, z in (("R", 1), ("S", -1))}
    u["P"] = P
    if vid == "klass" and period == "den":  # S2…R2 — из rynok побитно, R3 и S3 — от них же
        for imya in ("S2", "S1", "P", "R1", "R2"):
            u[imya] = bary[imya].to_numpy(np.float64)
        with np.errstate(invalid="ignore"):
            u["R3"], u["S3"] = H + 2.0 * (u["P"] - L), L - 2.0 * (H - u["P"])
    return np.column_stack([u[x] for x in NAZVANIYA])


def obem_sr_vremya(bary, dnej):
    """Среднее объёма баров с тем же временем начала за `dnej` предыдущих дней, где такой бар есть; меньше `dnej` таких дней — NaN."""
    vr = pd.DatetimeIndex(bary["vremya"])
    minuta = (vr.hour * 60 + vr.minute).to_numpy()
    v = pd.Series(bary["volume"].to_numpy(np.float64))
    return v.groupby(minuta).transform(lambda s: s.shift(1).rolling(dnej, min_periods=dnej).mean()).to_numpy(np.float64)


def maska_obema_vremya(bary, f):
    """`filtr_obem_vremya` = {"k", "dnej"}: объём бара ≥ k × среднее того же времени; NaN — нет входа."""
    sr = obem_sr_vremya(bary, int(f["dnej"]))
    with np.errstate(invalid="ignore"):
        return bary["volume"].to_numpy(np.float64) >= float(f["k"]) * sr


def sila_obem(bary, op):
    """`sila_po = "obem"`: volume / средний объём (того же времени при заданном `filtr_obem_vremya`, иначе `obem_sr`); NaN — 0."""
    f = op.get("filtr_obem_vremya")
    sr = obem_sr_vremya(bary, int(f["dnej"])) if f is not None else bary["obem_sr"].to_numpy(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = bary["volume"].to_numpy(np.float64) / np.where(sr > 0, sr, np.nan)
    return np.nan_to_num(s, nan=0.0)


if __name__ == "__main__":
    t = pd.DatetimeIndex(["2021-03-01 10:00", "2021-03-01 11:00", "2021-03-02 10:00"])
    b = pd.DataFrame({"vremya": t, "high": [110.0, 105.0, 107.0], "low": [95.0, 90.0, 99.0], "close": [100.0, 100.0, 101.0],
                      "volume": 1.0})
    m = matrica_urovnej(b, {"urovni_vid": "kamarilya"})
    assert np.isnan(m[:2]).all() and np.isclose(m[2, 6], 100 + 1.1 * 20 / 4), m
    print("c_urovni_dop: самопроверка пройдена")
