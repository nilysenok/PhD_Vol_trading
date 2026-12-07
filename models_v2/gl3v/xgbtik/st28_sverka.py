"""Круг 9 (лист К9-Л1): проверка сдвига (Д1) рядов g и m и таблица dev опор k, g, m без деревьев (`OPORY_dev.csv/.md`).

М17 dev: цель не позже 31.12.2021 (tp_h), год даты прогноза 2017–2021, rv цели > 0 и f конечен; QLIKE = r − ln r − 1, r = rv / f; среднее по бумагам среднего QLIKE бумаги.
Считаются только эти строки; ничего позже 2021 года не считается и не печатается. k — ряд p1 круга 8 (`st25_ryad.load_opora`)."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd

from . import st25_ryad as R25, st28_ryad as R
from .consts import DOC, HORIZONS
from .st25_sverka import _corrs

DEV_LAST = pd.Timestamp("2021-12-31")
DEV_YEARS = (2017, 2021)
OUT = DOC / "krug_9"
KNOWN_K = {1: 0.2928, 5: 0.3834, 22: 0.5216}


def m17_dev(ticker, date, rv, f, tp) -> float:
    d = pd.DataFrame({"t": np.asarray(ticker), "y": pd.to_datetime(np.asarray(date)).year, "rv": np.asarray(rv, float), "f": np.asarray(f, float), "tp": pd.to_datetime(np.asarray(tp))})
    d = d[d["y"].between(*DEV_YEARS) & (d["tp"] <= DEV_LAST) & (d["rv"] > 0) & np.isfinite(d["f"])]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["t"]).mean().mean())


def choose(ratio_g: float, ratio_m: float) -> str:
    """Для деревьев — опора с меньшим средним по трём горизонтам отношением dev к dev опоры k (карточка п. 4); при равенстве — g."""
    return "m" if ratio_m < ratio_g else "g"


def dev_values(p: pd.DataFrame, series: dict) -> dict:
    """{опора: {h: М17 dev}} на общих строках: у всех опор f конечен (иначе опоры считались бы на разных строках). series[v][h] — кадр опоры."""
    out = {v: {} for v in series}
    for h in HORIZONS:
        fin = np.logical_and.reduce([np.isfinite(series[v][h]["f"].to_numpy()) for v in series])
        for v in series:
            fr = series[v][h]
            if not (fr["ticker"].to_numpy() == p["ticker"].to_numpy()).all() or not (fr["date"].to_numpy() == p["date"].to_numpy()).all():
                raise ValueError(f"ряд {v} h{h} не выровнен с панелью")
            s = fr[fin]
            out[v][h] = m17_dev(s["ticker"], s["date"], p.loc[fin, f"y{h}"], s["f"], p.loc[fin, f"tp{h}"])
    return out


def table_rows(m: dict) -> list:
    rows = [["pokazatel", "h1", "h5", "h22", "sred"]]
    for v in ("k", "g", "m"):
        rows.append([f"M17 dev {v}"] + [f"{m[v][h]:.4f}" for h in HORIZONS] + [""])
    rat = {}
    for v in ("g", "m"):
        r = [m[v][h] / m["k"][h] for h in HORIZONS]
        rat[v] = float(np.mean(r))
        rows.append([f"{v} / k"] + [f"{x:.4f}" for x in r] + [f"{rat[v]:.4f}"])
    rows.append(["для деревьев выбрана", choose(rat["g"], rat["m"]), "", "", ""])
    return rows


def write_table(rows: list, root=OUT) -> None:
    root.mkdir(parents=True, exist_ok=True)
    with open(root / "OPORY_dev.csv", "w", newline="") as fh:
        csv.writer(fh).writerows(rows)
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    line = lambda r: "| " + " | ".join(c.ljust(w[i]) for i, c in enumerate(r)) + " |"  # noqa: E731
    md = ["# Опоры k, g, m без деревьев: М17 dev (2017–2021)", "", "Цель не позже 31.12.2021; меньше — лучше. k = p1 круга 8.", "", line(rows[0]), "|" + "|".join("-" * (x + 2) for x in w) + "|"]
    md += [line(r) for r in rows[1:]]
    (root / "OPORY_dev.md").write_text("\n".join(md) + "\n")


def dev_table(p: pd.DataFrame) -> bool:
    series = {"k": {h: R25.load_opora("p1", h) for h in HORIZONS}, "g": {h: R.load_opora("g", h) for h in HORIZONS}, "m": {h: R.load_opora("m", h) for h in HORIZONS}}
    m = dev_values(p, series)
    rows = table_rows(m)
    write_table(rows)
    for r in rows:
        print(" | ".join(r))
    good = all(round(m["k"][h], 4) == KNOWN_K[h] for h in HORIZONS)
    print(f"k совпадает с известными dev (0,2928 / 0,3834 / 0,5216): {good}")
    return good


def sdvig(p: pd.DataFrame) -> bool:
    """Д1 для g и m (как `st25_sverka.sdvig`): корреляция ln f строки t с ln RV дня t+s, s = −2…+1, строки 2017–2021; принято: максимум не при s = +1 и при s = 0 по уровням или приращениям."""
    ok, lr = True, np.log(p["rv"].where(p["rv"] > 0))
    fmt = lambda c: " ".join(f"{x:.4f}" for x in c)  # noqa: E731
    for v in R.VARIANTS:
        for h in HORIZONS:
            a = R.load_opora(v, h)["opora"]
            sel = p["date"].dt.year.between(2017, 2021).to_numpy()
            lv = _corrs(p, a.to_numpy(), lr, sel, False)
            dl = _corrs(p, a.groupby(p["ticker"], sort=False).diff().to_numpy(), lr, sel, True)
            good = int(np.argmax(lv)) != 3 and int(np.argmax(dl)) != 3 and 2 in (int(np.argmax(lv)), int(np.argmax(dl)))
            ok &= good
            print(f"{v} h{h}: s=-2..+1 | уровни {fmt(lv)} (макс s={(-2, -1, 0, 1)[int(np.argmax(lv))]}) | приращения {fmt(dl)} (макс s={(-2, -1, 0, 1)[int(np.argmax(dl))]}) -> {'ok' if good else 'НЕ НА МЕСТЕ'}")
    return ok
