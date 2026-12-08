"""Ядро разбора потерь Г7п (Z18): откуда берётся М17 и расстояние до цели. Разбор, не правило: прогнозов не строит.

Определение одно (Д7, `metr.py`): М17 = среднее по бумагам среднего QLIKE бумаги, QLIKE = r − ln r − 1, r = rv/f, строки rv > 0.
Вклад строки в М17 = loss / (T·n бумаги), T — число бумаг среза (17), n — число строк бумаги в срезе; сумма вкладов = М17.
Доля везде — доля М17 (вклад / М17), не доля суммы потерь по строкам. «Без …» — М17, пересчитанный на оставшихся строках.
Все «нижние границы» — задним числом, не прогноз: они используют rv, которого на дату прогноза нет.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import metr

POROG_SKACHKA = 3.0  # скачок: r = rv/f > 3
MIN_BUMAG_SOBYTIE = 5  # общее событие: дата, где r > 3 у ≥ 5 бумаг
KS_DAT = (1, 5, 10, 22)
DOLYA_STROK = 0.01
KORZ_KRAYA = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, np.inf)
KORZ_IMENA = ("<0.25", "0.25-0.5", "0.5-1", "1-2", "2-4", ">4")
_NUZHNO = {"ticker", "date", "tp", "f", "rv"}


def vesa(d: pd.DataFrame) -> pd.DataFrame:
    """Добавляет n, w = 1/(T·n бумаги), vklad = loss·w; T — число бумаг в `d` (веса пересчитываются заново)."""
    d = d.copy()
    d["n"] = d.groupby("ticker")["ticker"].transform("size")
    d["w"] = 1.0 / (d["ticker"].nunique() * d["n"])
    d["vklad"] = d["loss"] * d["w"]
    return d


def podgotovka(ryad: pd.DataFrame) -> pd.DataFrame:
    """Строки rv > 0 с r, ln r, loss, годом даты прогноза и весами; пустая лента, f ≤ 0 и нечисловой f — ошибка, не подмена."""
    if not _NUZHNO <= set(ryad.columns):
        raise ValueError(f"нет столбцов {sorted(_NUZHNO - set(ryad.columns))}")
    if len(ryad) == 0:
        raise ValueError("пустая лента")
    rv = ryad["rv"]
    d = ryad[rv.notna() & np.isfinite(rv) & (rv > 0)].copy()
    if d.empty:
        raise ValueError("нет строк с rv > 0")
    if not (np.isfinite(d["f"]) & (d["f"] > 0)).all():
        raise ValueError("f ≤ 0 или нечисловой при rv > 0: QLIKE не определён")
    d = d.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    d["r"] = d["rv"] / d["f"]
    d["lr"] = np.log(d["r"])
    d["loss"] = metr.qlike(d["f"], d["rv"])
    d["god"] = d["date"].dt.year
    return vesa(d)


def m17(d: pd.DataFrame) -> float:
    """М17 независимо от весов: среднее по бумагам среднего loss бумаги."""
    return float(d.groupby("ticker")["loss"].mean().mean())


def bez(d: pd.DataFrame, maska) -> float:
    """М17 на строках без `maska` (веса заново); пусто — nan."""
    rest = d[~np.asarray(maska, dtype=bool)]
    return float("nan") if rest.empty else m17(rest)


def po_datam(d: pd.DataFrame) -> pd.DataFrame:
    """Даты прогноза по убыванию вклада (при равенстве — раньше): vklad, n_bumag, n_r3 (бумаг с r > 3), tp (самая частая цель даты)."""
    g = d.assign(r3=d["r"] > POROG_SKACHKA).groupby("date")
    t = pd.DataFrame({
        "vklad": g["vklad"].sum(), "n_bumag": g.size(), "n_r3": g["r3"].sum().astype(int),
        "tp": g["tp"].agg(lambda s: s.mode().min()),
    })
    return t.sort_values("vklad", ascending=False, kind="mergesort")


def koncentraciya(d: pd.DataFrame) -> list:
    """Доля М17 от k дат с наибольшим вкладом (k = 1, 5, 10, 22) и от 1 % строк с наибольшим вкладом; М17 без них."""
    m, t, rows = m17(d), po_datam(d), []
    for k in KS_DAT:
        mask = d["date"].isin(t.index[:k]).to_numpy()
        rows.append({"kategoriya": f"{k} дат", "n": k, "dolya": d.loc[mask, "vklad"].sum() / m, "m17_bez": bez(d, mask)})
    kk = max(1, math.ceil(DOLYA_STROK * len(d)))
    mask = np.zeros(len(d), dtype=bool)
    mask[d.sort_values("vklad", ascending=False, kind="mergesort").index[:kk].to_numpy()] = True
    rows.append({"kategoriya": "1% строк", "n": kk, "dolya": d.loc[mask, "vklad"].sum() / m, "m17_bez": bez(d, mask)})
    return rows


def korziny(d: pd.DataFrame) -> list:
    """Корзины r: число строк и доля М17; плюс r > 1 (занижение прогноза) и r < 1 (завышение)."""
    m, rows = m17(d), []
    kor = pd.cut(d["r"], bins=list(KORZ_KRAYA), right=False, labels=list(KORZ_IMENA))
    for im in KORZ_IMENA:
        mk = (kor == im).to_numpy()
        rows.append({"korzina": im, "n": int(mk.sum()), "dolya_strok": mk.mean(), "dolya_m17": d.loc[mk, "vklad"].sum() / m})
    for im, mk in (("r>1 занижение", d["r"] > 1), ("r<1 завышение", d["r"] < 1)):
        mk = mk.to_numpy()
        rows.append({"korzina": im, "n": int(mk.sum()), "dolya_strok": mk.mean(), "dolya_m17": d.loc[mk, "vklad"].sum() / m})
    return rows


def _qlike_lr(lr) -> np.ndarray:
    return np.exp(lr) - lr - 1.0


def _m17_lr(d: pd.DataFrame, lr) -> float:
    """М17 для заменённого ln r (строки и веса те же): Σ w·QLIKE."""
    return float((d["w"] * _qlike_lr(lr)).sum())


def _mnozhitel_gruppy(d: pd.DataFrame, r: pd.Series, klyuch) -> pd.Series:
    """Множитель группы, минимизирующий Σ w·QLIKE(r/k): k = взвешенное среднее r группы (Σ w·r / Σ w)."""
    return (d["w"] * r).groupby(klyuch).transform("sum") / d["w"].groupby(klyuch).transform("sum")


def _m17_r(d: pd.DataFrame, r) -> float:
    return float((d["w"] * (r - np.log(r) - 1.0)).sum())


def uroven_opt(d: pd.DataFrame) -> float:
    """М17 при точном годовом уровне бумаги: f → f·k, k = среднее r бумаги-года (оптимум QLIKE; не больше М17). Задним числом, не прогноз."""
    return _m17_r(d, d["r"] / _mnozhitel_gruppy(d, d["r"], [d["ticker"], d["god"]]))


def _sovmestnyj_opt(d: pd.DataFrame, krug: int = 200, tol: float = 1e-13) -> float:
    """М17 при множителях k_d·k_бумага-год, оптимальных вместе (поочерёдная минимизация; задача выпуклая в ln k)."""
    kb, kd, prev = [d["ticker"], d["god"]], d["date"], float("inf")
    kdv = pd.Series(1.0, index=d.index)
    for _ in range(krug):
        kbv = _mnozhitel_gruppy(d, d["r"] / kdv, kb)
        kdv = _mnozhitel_gruppy(d, d["r"] / kbv, kd)
        cur = _m17_r(d, d["r"] / (kdv * kbv))
        if prev - cur < tol:
            break
        prev = cur
    return cur


def obshchee_svoe(d: pd.DataFrame) -> dict:
    """ln r = c_d (среднее по бумагам даты) + a (среднее остатка по бумаге-году) + ε; нижние границы М17 задним числом, не прогноз.

    Основные (*_opt) — множитель, оптимальный для QLIKE (среднее r): а — известен общий множитель даты; б — известен уровень
    бумаги за год; в — оба вместе. *_log — тот же множитель по среднему ln r (геометрический уровень): не оптимален для QLIKE,
    б_log может быть выше М17 — это не граница.
    """
    kl = [d["ticker"], d["god"]]
    c = d.groupby("date")["lr"].transform("mean")
    a = (d["lr"] - c).groupby(kl).transform("mean")
    lb = d["lr"].groupby(kl).transform("mean")
    return {
        "m17": m17(d), "a_opt": _m17_r(d, d["r"] / _mnozhitel_gruppy(d, d["r"], d["date"])), "b_opt": uroven_opt(d), "v_opt": _sovmestnyj_opt(d),
        "a_log": _m17_lr(d, d["lr"] - c), "b_log": _m17_lr(d, d["lr"] - lb), "v_log": _m17_lr(d, d["lr"] - c - a),
        "sred_lnr": float(d["lr"].mean()), "sd_lnr": float(d["lr"].std(ddof=0)), "sd_c": float(c.std(ddof=0)),
        "sd_a": float(a.std(ddof=0)), "sd_eps": float((d["lr"] - c - a).std(ddof=0)),
    }


def maski_skachkov(d: pd.DataFrame) -> dict:
    """Скачок r > 3; общее событие — дата, где r > 3 у ≥ 5 бумаг; одиночный скачок — скачок на дате не из общих событий."""
    t = po_datam(d)
    dat_sob = t.index[t["n_r3"] >= MIN_BUMAG_SOBYTIE]
    skachok = (d["r"] > POROG_SKACHKA).to_numpy()
    v_sob = d["date"].isin(dat_sob).to_numpy()
    return {"dat_sob": dat_sob, "skachok": skachok, "data_sob": v_sob, "v_sob": skachok & v_sob, "odin": skachok & ~v_sob}


def skachki(d: pd.DataFrame) -> dict:
    """Сводка по скачкам: число, доля М17, сколько в общих событиях и сколько одиночных; М17 без дат общих событий."""
    m, mk = m17(d), maski_skachkov(d)
    out = {"n_dat": int(d["date"].nunique()), "n_dat_sob": len(mk["dat_sob"]), "m17_bez_dat_sob": bez(d, mk["data_sob"])}
    for im, mm in (("skachki", mk["skachok"]), ("v_sob", mk["v_sob"]), ("odin", mk["odin"])):
        out[f"n_{im}"], out[f"dolya_{im}"] = int(mm.sum()), d.loc[mm, "vklad"].sum() / m
    out["m17_bez_odin"] = bez(d, mk["odin"])
    return out


def chasti(d: pd.DataFrame, cel: float) -> dict:
    """Расстояние D = М17 − цель по частям; порядок заранее: (i) даты общих событий убраны, (ii) ещё одиночные скачки убраны,
    (iii) на оставшихся строках известен уровень бумаги-года, (iv) остаток D. Часть = min(снижение шага, остаток D) ≥ 0; D ≤ 0 — части 0.
    s1–s3 — снижения каждого шага отдельно от М17 (без порядка)."""
    m, mk = m17(d), maski_skachkov(d)
    m1 = bez(d, mk["data_sob"])
    d2 = vesa(d[~mk["data_sob"] & ~mk["odin"]])
    m2 = m17(d2)
    m3 = uroven_opt(d2)
    dist, red, parts = m - cel, (m - m1, m1 - m2, m2 - m3), []
    ost_d = max(dist, 0.0)
    for r in red:
        p = max(0.0, min(r, ost_d))
        parts.append(p)
        ost_d -= p
    return {
        "m17": m, "cel": cel, "D": dist, "R1": red[0], "R2": red[1], "R3": red[2], "M1": m1, "M2": m2, "M3": m3,
        "p1": parts[0], "p2": parts[1], "p3": parts[2], "p4": max(dist, 0.0) - sum(parts),
        "s1": m - m1, "s2": m - bez(d, mk["odin"]), "s3": m - uroven_opt(d), "n_dat_sob": len(mk["dat_sob"]), "n_odin": int(mk["odin"].sum()),
    }


def po_bumagam(d: pd.DataFrame, cel: float) -> pd.DataFrame:
    """По бумагам: среднее loss q, превышение над целью при равном распределении цели (q − цель)/T и доля D; Σ превышений = М17 − цель."""
    q = d.groupby("ticker")["loss"].agg(["size", "mean"]).rename(columns={"size": "n", "mean": "q"})
    q["izb"] = (q["q"] - cel) / len(q)
    dist = float(q["izb"].sum())
    q["dolya_D"] = q["izb"] / dist if dist > 0 else float("nan")  # при D ≤ 0 «доля расстояния» не определена
    return q.reset_index()


def po_godam(d: pd.DataFrame, cel: float) -> pd.DataFrame:
    """По годам даты прогноза: вклад в М17, вес года (доля веса строк), превышение = вклад − цель·вес; Σ = М17 − цель."""
    g = d.groupby("god")
    t = pd.DataFrame({"n": g.size(), "ves": g["w"].sum(), "vklad": g["vklad"].sum()})
    t["sred"] = t["vklad"] / t["ves"]
    t["izb"] = t["vklad"] - cel * t["ves"]
    dist = float(t["izb"].sum())
    t["dolya_D"] = t["izb"] / dist if dist > 0 else float("nan")
    return t.reset_index()


def effekt_flaga(d: pd.DataFrame, mask) -> dict:
    """Флаг, известный на дату прогноза: число строк, средняя потеря строки с флагом и без, доля М17 в строках с флагом, избыток
    (М17 − М17 без этих строк: сколько давали бы строки с флагом при среднем уровне остальных; потолок, не прогноз)."""
    mask, m = np.asarray(mask, dtype=bool), m17(d)
    n = int(mask.sum())
    nan = float("nan")
    return {
        "n": n, "dolya_strok": n / len(d),
        "sred_s": float(d.loc[mask, "loss"].mean()) if n else nan,
        "sred_bez": float(d.loc[~mask, "loss"].mean()) if n < len(d) else nan,
        "dolya_m17": float(d.loc[mask, "vklad"].sum() / m), "izb": m - bez(d, mask) if n < len(d) else nan,
    }
