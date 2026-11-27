"""Таблица по годам и бумагам для GJR (основная строка), LSTM и GRU против HAR-J К0 (Ж-312 Р2-M7, п. 5) — через `common/m17.robust`.

python3 -m models_v2.gl3v.m7z.gjr_nn_years --write | --check     # GJR_NN_YEARS.md, GJR_NN_YEARS.csv; --check пересобирает из рядов и ничего не пишет
Ключи — общие для четырёх рядов (`evalq.align`, строгое выравнивание); окно full 2017–2025. Год, где бумаг на общих ключах не 17 (2017: у GJR нет MTLR — отказ подгонки), М17 не считается (`m17.M17Refusal`) —
показан прочерк и число бумаг. Бумаги не исключаются.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17

from . import gjrd_tab as G
from . import nn_close_tab as T
from ..m7 import spec

DOC = spec.ROOT / "docs/otchety/gl3v/M7"
MD, CSV = DOC / "GJR_NN_YEARS.md", DOC / "GJR_NN_YEARS.csv"
NAMES = ("gjr", "lstm", "gru", "k0")
LABEL = {"gjr": "GJR (основная)", "lstm": "LSTM", "gru": "GRU", "k0": "HAR-J К0"}
YEARS = tuple(range(2017, 2026))
TOL = 1e-9


def load_L(h: int) -> pd.DataFrame:
    fr = {"gjr": G._rd(spec.OUT / f"M7-GJRZ-full_h{h}.parquet", "y", "f"), "lstm": T.fr(T.read_nn("lstm", "full", h)),
          "gru": T.fr(T.read_nn("gru", "full", h)), "k0": T.read_k0(h)}
    ix = None
    for d in fr.values():
        k = pd.MultiIndex.from_frame(d[(d["rv"] > 0) & d["date"].dt.year.isin(YEARS)][["date", "ticker"]])
        ix = k if ix is None else ix.intersection(k)
    return evalq.align({n: T.cut(d, ix) for n, d in fr.items()})


def year_rows(L: pd.DataFrame, h: int) -> list:
    rows = []
    for y in YEARS:
        n_t = L.loc[L["year"] == y, "ticker"].nunique()
        try:
            rb = m17.robust(L, list(NAMES), (y,), base="k0", tol=TOL)
        except m17.M17Refusal:
            rb = None
        for n in NAMES:
            r = rb[n] if rb else {}
            rows.append({"kind": "year", "key": y, "h": h, "series": n, "n_tickers": n_t, "m17": r.get("m17", np.nan), "median": r.get("median", np.nan),
                         "min": r.get("min", np.nan), "max": r.get("max", np.nan), "n_impr": r.get("n_impr"), "n_worse": r.get("n_worse"), "n_eq": r.get("n_eq")})
    return rows


def ticker_rows(L: pd.DataFrame, h: int) -> list:
    T_ = m17.per_ticker(L, list(NAMES), YEARS)
    rows = []
    for tk, q in T_.iterrows():
        for n in NAMES:
            rows.append({"kind": "ticker", "key": tk, "h": h, "series": n, "n_tickers": 1, "m17": float(q[n]), "median": np.nan, "min": np.nan, "max": np.nan,
                         "n_impr": int(n != "k0" and q["k0"] - q[n] > TOL), "n_worse": int(n != "k0" and q["k0"] - q[n] < -TOL), "n_eq": int(n != "k0" and abs(q["k0"] - q[n]) <= TOL)})
    return rows


def build() -> pd.DataFrame:
    rows = []
    for h in spec.HORIZONS:
        L = load_L(h)
        rows += year_rows(L, h) + ticker_rows(L, h)
    return pd.DataFrame(rows)


def f4(x) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.4f}"


def render(A: pd.DataFrame) -> str:
    out = ["# GJR_NN_YEARS — GJR (основная строка), LSTM, GRU и HAR-J К0 по годам и бумагам (Ж-312, лист Р2-M7)",
           "Статус: исследовательский результат, окно full 2017–2025; все числа пересобираются `python3 -m models_v2.gl3v.m7z.gjr_nn_years --check` из рядов `M7-GJRZ-full`, `M7-LSTM-full`, "
           "`M7-GRU-full`, `T1-FULL-K0` через `common/m17.robust` (М17 — среднее по 17 бумагам QLIKE бумаги внутри года; «л/х/р» — число бумаг, где модель лучше / хуже / равна К0 при допуске 1e-9). "
           "Общие ключи четырёх рядов (`align`). 2017: у GJR нет MTLR (отказ подгонки, `GJR_REPORT.md` разд. 6), на общих ключах 16 бумаг — М17 не считается (отказ `m17`, бумаги не исключаются)."]
    for h in spec.HORIZONS:
        a = A[(A["h"] == h) & (A["kind"] == "year")]
        rows = []
        for y in YEARS:
            g = a[a["key"] == y].set_index("series")
            rows.append([y, int(g["n_tickers"].iloc[0])] + [f4(g.loc[n, "m17"]) + ("" if n == "k0" or pd.isna(g.loc[n, "n_impr"]) else
                                                                                f" ({int(g.loc[n, 'n_impr'])}/{int(g.loc[n, 'n_worse'])}/{int(g.loc[n, 'n_eq'])})") for n in NAMES])
        out.append(f"## h = {h}: М17 по годам (в скобках л/х/р против К0)\n\n" + G.md(rows, ["Год", "бумаг"] + [LABEL[n] for n in NAMES]))
        t = A[(A["h"] == h) & (A["kind"] == "ticker")]
        rows = [[tk] + [f4(t[(t["key"] == tk) & (t["series"] == n)]["m17"].iloc[0]) for n in NAMES] for tk in sorted(t["key"].unique())]
        out.append(f"## h = {h}: QLIKE по бумагам, 2017–2025\n\n" + G.md(rows, ["Бумага"] + [LABEL[n] for n in NAMES]))
    return "\n\n".join(out) + "\n"


def texts() -> dict:
    A = build()
    return {MD: render(A), CSV: A.to_csv(index=False, float_format="%.12g")}


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print(__doc__)
        return 2
    tx = texts()
    if argv == ["--check"]:
        bad = [f"{p.name}: не совпал с пересборкой из рядов" for p, t in tx.items() if not p.exists() or p.read_text(encoding="utf-8") != t]
        print("OK: таблица совпала с пересборкой" if not bad else "ПРОВАЛ:\n" + "\n".join(bad))
        return 1 if bad else 0
    for p, t in tx.items():
        p.write_text(t, encoding="utf-8")
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
