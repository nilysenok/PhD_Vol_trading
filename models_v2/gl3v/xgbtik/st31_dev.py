"""Круг 10 (лист К10-Л1): таблица dev 13 опор без деревьев (`OPORY_K10_dev.csv/.md`) и выбор опоры для деревьев (карточка К10 п. 3–4).

М17 dev — штатным кодом пакета (`ocenka.metrics` с окном `ocenka.DEV`: годы даты прогноза 2017–2021, цель не позже 31.12.2021): формы `ocenka.FORMS` (exp, T2a, T2b); считаются только эти строки,
ничего позже 2021 года не считается и не печатается. s² форм — по остаткам ln RV − опора ТОЛЬКО прошлых строк: s2_tr(бумага, Y) — строки с целью до 01.01.Y (как final_train без окна), s2_val — строки года Y−1 с целью
до 01.01.Y (как tune_val); опора на этих строках — тот же честный ряд (`T27o_0` листа К10-Л2 берёт те же остатки у ячейки без деревьев). Строки сравнения — общие: у всех 13 опор и у K14 (`p1`) значение конечно.
Для деревьев выбрана опора из шести с окном 62 с наименьшим средним по трём горизонтам отношением dev (лучшая из форм) к dev HAR-J K14 (`p1`, форма exp); равенство — первая по порядку `NAMES`."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd

from . import ocenka, st25_ryad as R25, st31_engine as E, st31_ryad as R
from .consts import DOC, EPS, HORIZONS

OUT = DOC / "krug_10"
KNOWN_K = {1: 0.2928, 5: 0.3834, 22: 0.5216}
DEV_YEARS = tuple(range(2017, 2022))
DEV_LAST = pd.Timestamp("2021-12-31")
FORMS = ocenka.FORMS
REFS = E.NAMES + ("st",)


def s2_frame(p: pd.DataFrame, opora: np.ndarray, h: int) -> pd.DataFrame:
    """(бумага, год Y) → s2_tr, s2_val по остаткам ln(RV + EPS) − опора строк с целью, закрытой до 01.01.Y (s2_val — строки года Y−1); ddof = 1, строки rv ≤ 0 исключены."""
    raw, tp = p[f"y{h}"].to_numpy(dtype=float), p[f"tp{h}"].to_numpy()
    with np.errstate(all="ignore"):
        res = np.log(raw + EPS) - opora
    ok = np.isfinite(res) & (raw > 0)
    out, yr = [], p["date"].dt.year.to_numpy()
    for t, ix in p.groupby("ticker", sort=False).indices.items():
        for Y in DEV_YEARS:
            past = ix[ok[ix] & (tp[ix] < np.datetime64(pd.Timestamp(Y, 1, 1)))]
            val = past[yr[past] == Y - 1]
            v = lambda a: float(np.var(res[a], ddof=1)) if len(a) > 1 else np.nan  # noqa: E731
            out.append((t, Y, v(past), v(val)))
    return pd.DataFrame(out, columns=["ticker", "year", "s2_tr", "s2_val"])


def rows_for(p: pd.DataFrame, fr: pd.DataFrame, h: int, keep: np.ndarray) -> pd.DataFrame:
    """Строки в формате ячейки (date, ticker, rv, yhat, s2_tr, s2_val): годы 2017–2021, цель не позже 31.12.2021, строки keep."""
    tp = pd.to_datetime(p[f"tp{h}"])
    sel = keep & p["date"].dt.year.between(2017, 2021).to_numpy() & (tp <= DEV_LAST).to_numpy()
    d = pd.DataFrame({"date": p["date"], "ticker": p["ticker"], "year": p["date"].dt.year, "rv": p[f"y{h}"], "yhat": fr["opora"]})[sel]
    return d.merge(s2_frame(p, fr["opora"].to_numpy(), h), on=["ticker", "year"], how="left", validate="many_to_one").drop(columns="year")


def dev_values(p: pd.DataFrame, series: dict) -> dict:
    """{опора: {h: {форма: М17 dev}}} на общих строках. series[имя][h] — кадр опоры (выровнен с панелью); у `p1` берётся форма exp (без s²)."""
    out = {n: {} for n in series}
    for h in HORIZONS:
        keep = np.logical_and.reduce([np.isfinite(series[n][h]["opora"].to_numpy()) for n in series])
        for n in series:
            fr = series[n][h]
            if not ((fr["ticker"].to_numpy() == p["ticker"].to_numpy()).all() and (fr["date"].to_numpy() == p["date"].to_numpy()).all()):
                raise ValueError(f"ряд {n} h{h} не выровнен с панелью")
            m = {f: v for f, met, v in ocenka.metrics(rows_for(p, fr, h, keep), ocenka.DEV) if met == "M17"}
            out[n][h] = m if n != "p1" else {"exp": m["exp"]}
    return out


def best(m: dict) -> tuple:
    """(форма, М17) — лучшая форма (наименьшая М17); равенство — первая по порядку FORMS."""
    f = min((x for x in FORMS if x in m and np.isfinite(m[x])), key=lambda x: m[x])
    return f, m[f]


def choose(ratios: dict) -> str:
    """Для деревьев: среди опор с окном 62 (`l??62?`) — наименьшее среднее отношение; равенство — первая по порядку."""
    cand = [n for n in E.NAMES if n[2:-1] == "62"]
    return min(cand, key=lambda n: ratios[n])


def table_rows(m: dict) -> list:
    rows = [["pokazatel", "h1", "h5", "h22", "sred"], ["K14 dev"] + [f"{m['p1'][h]['exp']:.4f}" for h in HORIZONS] + [""]]
    ratios = {}
    for n in REFS:
        bf = {h: best(m[n][h]) for h in HORIZONS}
        r_b = [bf[h][1] / m["p1"][h]["exp"] for h in HORIZONS]
        r_e = [m[n][h]["exp"] / m["p1"][h]["exp"] for h in HORIZONS]
        ratios[n] = float(np.mean(r_b))
        rows += [[f"{n} exp"] + [f"{m[n][h]['exp']:.4f}" for h in HORIZONS] + [""], [f"{n} luch"] + [f"{bf[h][1]:.4f}" for h in HORIZONS] + [""],
                 [f"{n} forma"] + [bf[h][0] for h in HORIZONS] + [""], [f"{n} / K14"] + [f"{x:.4f}" for x in r_b] + [f"{ratios[n]:.4f}"],
                 [f"{n} exp/K14"] + [f"{x:.4f}" for x in r_e] + [f"{float(np.mean(r_e)):.4f}"]]
    rows.append(["для деревьев выбрана", choose(ratios), "", "", ""])
    return rows


def write_table(rows: list, root=OUT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "OPORY_K10_dev.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    line = lambda r: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    md = ["# 13 опор без деревьев: М17 dev", "", "Цель не позже 31.12.2021; меньше — лучше.", "luch — лучшая форма, exp — как есть,", "/ K14 — отношение к HAR-J K14 (dev).", "", line(rows[0]),
          "|" + "|".join("-" * (x + 2) for x in w) + "|"]
    md += [line(r) for r in rows[1:]]
    (root / "OPORY_K10_dev.md").write_text("\n".join(md) + "\n")


def dev_table(p: pd.DataFrame) -> bool:
    series = {n: {h: R.load_opora(n, h) for h in HORIZONS} for n in REFS}
    series["p1"] = {h: R25.load_opora("p1", h) for h in HORIZONS}
    m = dev_values(p, series)
    rows = table_rows(m)
    write_table(rows)
    for r in rows:
        print(" | ".join(r))
    good = all(round(m["p1"][h]["exp"], 4) == KNOWN_K[h] for h in HORIZONS)
    print(f"K14 совпадает с известными dev (0,2928 / 0,3834 / 0,5216): {good}")
    return good
