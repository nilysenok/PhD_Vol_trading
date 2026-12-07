"""Круг 8 (лист К8-Л1): сверка ряда опоры П1 с готовыми рядами K14 HAR-J (известный ответ), М17 чтения А, проверка сдвига (Д1), строки ранних лет.

Ряды K14 — только чтение (`…_gl3v_harj/docs/plany/harj/ITOG2/ryady/HARJ_K14.L6250.J5-6-8-10-12.W62.U125_h{1,5,22}.parquet`, sha256 — в `ITOG2/ZAPISKA_CHATAM.md`); код HAR-J не импортируется.
Чтение А: год даты прогноза 2017–2025, rv > 0; М17 = среднее по 17 бумагам среднего QLIKE бумаги, QLIKE = r − ln r − 1, r = rv / f."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd

from . import st25_ryad as R
from .consts import DOC, HORIZONS, MATRIX
from .store import sha_file

K14_DIR = Path("/Users/nilysenok/Developer/PhD_Vol_trading_gl3v_harj/docs/plany/harj/ITOG2/ryady")
K14_ID = "HARJ_K14.L6250.J5-6-8-10-12.W62.U125"
K14_SHA = {1: "e7d87a9e1ea6c1a48f05763b93d120c39970ef0e8e059142dd2ee6377926afe2", 5: "4918b33c57e222cfc2a4d09d4ce5a90bd39f818f6e043d7c35f60f050426a91e",
           22: "99d8bdf53b5104101989d41777a8f401c4160d53354dbfa4abc4329f01aa3b73"}
M17_KNOWN = {1: 0.482459, 5: 0.729579, 22: 0.901400}
N_ROWS, TOL = 39492, 1e-9
SVERKA_CSV = DOC / "krug_8/OPORA_SVERKA.csv"


def m17(ticker, date, rv, f) -> float:
    """Чтение А: даты прогноза 2017–2025, rv > 0 и f конечен; среднее по бумагам среднего QLIKE."""
    d = pd.DataFrame({"t": np.asarray(ticker), "y": pd.to_datetime(np.asarray(date)).year, "rv": np.asarray(rv, float), "f": np.asarray(f, float)})
    d = d[d["y"].between(2017, 2025) & (d["rv"] > 0) & np.isfinite(d["f"])]
    r = d["rv"] / d["f"]
    return float((r - np.log(r) - 1).groupby(d["t"]).mean().mean())


def panel_vs_matrix(p: pd.DataFrame) -> bool:
    """Панель счёта совпадает с `matrica_234.parquet` по ключам и столбцам rv, close, jump, volume, rsv_neg (побитно)."""
    cols = ["rv", "close", "jump", "volume", "rsv_neg"]
    m = pd.read_parquet(MATRIX, columns=["date", "ticker"] + cols)
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["ticker", "date"]).reset_index(drop=True)
    if len(m) != len(p) or not (m[["ticker", "date"]].values == p[["ticker", "date"]].values).all():
        return False
    return all(np.array_equal(m[c].to_numpy(float), p[c].to_numpy(float), equal_nan=True) for c in cols)


def read_k14(h: int) -> pd.DataFrame:
    f = K14_DIR / f"{K14_ID}_h{h}.parquet"
    if sha_file(f) != K14_SHA[h]:
        raise ValueError(f"{f.name}: sha256 не равен записке ITOG2/ZAPISKA_CHATAM.md")
    return pd.read_parquet(f)


def compare(p: pd.DataFrame, fr: pd.DataFrame, ref: pd.DataFrame, h: int) -> dict:
    """Сверка кадра опоры с рядом K14 на датах прогноза 2017–2025 (строки с целью в панели)."""
    rv = p[f"y{h}"].to_numpy(float)
    ev = (fr["date"].dt.year.between(2017, 2025) & np.isfinite(rv)).to_numpy()
    mine = fr[ev].assign(rv=rv[ev])
    mg = mine.merge(ref, on=["ticker", "date"], how="inner", suffixes=("", "_k14"), validate="one_to_one")
    rel = np.abs(mg["f"] - mg["f_k14"]) / np.abs(mg["f_k14"])
    mrel = float(rel.max()) if len(mg) else float("nan")
    return {"h": h, "strok_k14": len(ref), "strok_moih": int(ev.sum()), "sovpalo": int((rel <= TOL).sum()), "repl_ravny": int((mg["repl"] == mg["repl_k14"]).sum()),
            "rv_ravny": int((mg["rv"] == mg["rv_k14"]).sum()), "max_otn": mrel, "f_konechen": int(np.isfinite(mine["f"]).sum()),
            "n_par_min": int(mine["n_par"].min()), "m17_moj": m17(mine["ticker"], mine["date"], mine["rv"], mine["f"]),
            "m17_k14": m17(ref["ticker"], ref["date"], ref["rv"], ref["f"])}


def sverka(p: pd.DataFrame) -> bool:
    ok = panel_vs_matrix(p)
    print(f"панель == matrica_234 (ключи, rv, close, jump, volume, rsv_neg побитно): {ok}")
    rows = []
    for h in HORIZONS:
        fr, _ = R.build(p, "p1", h)
        r = compare(p, fr, read_k14(h), h)
        good = (r["strok_k14"] == r["strok_moih"] == r["sovpalo"] == r["repl_ravny"] == r["rv_ravny"] == r["f_konechen"] == N_ROWS and r["max_otn"] <= TOL
                and r["n_par_min"] >= 250 and round(r["m17_moj"], 6) == M17_KNOWN[h] == round(r["m17_k14"], 6))
        print(f"h{h}: " + ", ".join(f"{k}={v:.3e}" if k == "max_otn" else f"{k}={v:.6f}" if k.startswith("m17") else f"{k}={v}" for k, v in r.items() if k != "h") + f" -> {'ok' if good else 'НЕ СОВПАЛО'}")
        ok &= good
        rows.append(r)
    SVERKA_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(SVERKA_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6e}" if k == "max_otn" else f"{v:.6f}" if k.startswith("m17") else v) for k, v in r.items()})
    return ok


def _corrs(p: pd.DataFrame, a: np.ndarray, base: pd.Series, sel: np.ndarray, diff: bool) -> list:
    """Корреляции a с base (diff — с приращением за строку бумаги) при сдвигах s = −2…+1: значение base в строке t + s."""
    g = base.groupby(p["ticker"], sort=False)
    out = []
    for s in (-2, -1, 0, 1):
        x = (g.shift(-s) - g.shift(-s + 1)).to_numpy() if diff else g.shift(-s).to_numpy()
        m = sel & np.isfinite(x) & np.isfinite(a)
        out.append(float(np.corrcoef(a[m], x[m])[0, 1]))
    return out


def sdvig(p: pd.DataFrame) -> bool:
    """Д1 для опоры (ln f строки t), строки 2017–2021: корреляция с ln RV дня t+s, s = −2…+1, по уровням и по приращениям (ряд оконный); справкой — с ln RV цели. Принято: максимум не на s = +1
    (будущее не выигрывает) и на s = 0 хотя бы у одной из двух проверок. У h22 уровни — плоский профиль (сглаженная опора), решает проверка по приращениям."""
    ok = True
    lr = np.log(p["rv"].where(p["rv"] > 0))
    fmt = lambda c: " ".join(f"{x:.4f}" for x in c)
    for v in R.VARIANTS:
        for h in HORIZONS:
            fr, _ = R.build(p, v, h)
            a = fr["opora"]
            sel = fr["date"].dt.year.between(2017, 2021).to_numpy()
            lv, tg = _corrs(p, a.to_numpy(), lr, sel, False), _corrs(p, a.to_numpy(), np.log(p[f"y{h}"].where(p[f"y{h}"] > 0)), sel, False)
            dl = _corrs(p, a.groupby(p["ticker"], sort=False).diff().to_numpy(), lr, sel, True)
            good = int(np.argmax(lv)) != 3 and int(np.argmax(dl)) != 3 and 2 in (int(np.argmax(lv)), int(np.argmax(dl)))
            ok &= good
            print(f"{v} h{h}: s=-2..+1 | уровни {fmt(lv)} (макс s={(-2, -1, 0, 1)[int(np.argmax(lv))]}) | приращения {fmt(dl)} (макс s={(-2, -1, 0, 1)[int(np.argmax(dl))]}) | ln RV цели {fmt(tg)} -> {'ok' if good else 'НЕ НА МЕСТЕ'}")
    return ok


def rannie(p: pd.DataFrame) -> pd.DataFrame:
    """Число строк по годам и правилам (по всем бумагам) для каждого варианта и горизонта; печатаются годы, где есть не только k14."""
    out = []
    for v in R.VARIANTS:
        for h in HORIZONS:
            fr, _ = R.build(p, v, h)
            g = fr.groupby(["yakor", "pravilo"]).size().rename("strok").reset_index().assign(variant=v, h=h)
            out.append(g)
    t = pd.concat(out, ignore_index=True)
    bad = set(t.loc[t["pravilo"] != "k14", "yakor"])
    print(t[t["yakor"].isin(bad)].sort_values(["variant", "h", "yakor", "pravilo"]).to_string(index=False))
    return t
