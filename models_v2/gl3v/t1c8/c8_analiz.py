"""Разбор КЛ1 на HAR-J h22 (ANALIZ цикла 8): таблицы по годам и срезам из сохранённого ряда `t1_final` (КЛ0) и множителей `kal.pit`.

Диагностика, не выбор (толкования (70), (71)): dev — основа выводов, full — «просмотр»; «оракул» — c = среднее y/F года (видит факт года) — только граница.
python3 -W ignore -m models_v2.gl3v.t1c8.c8_analiz --write | --check   (ничего, кроме `analiz_*.csv`, не пишет)"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq, m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.kal import calc, evalu, pit
from . import c8_spec as S

YEARS = tuple(range(2017, 2026))
CUTS = (("full", WINDOWS["full"]), ("full без 2022", tuple(y for y in WINDOWS["full"] if y != 2022)),
        ("full без 2020 и 2022", tuple(y for y in WINDOWS["full"] if y not in (2020, 2022))), ("dev", WINDOWS["dev"]),
        ("dev без 2020", tuple(y for y in WINDOWS["dev"] if y != 2020)))


def _m17(L: pd.DataFrame, col: str, years) -> float:
    return float(m17.m17(m17.per_ticker(L, [col], years))[col])


def frames() -> tuple:
    """(кадр КЛ0 с t⁺, КЛ1, оракульный c по году) — один кадр `t1_final` h22."""
    (base,) = calc.load_frames("t1_final", S.H)
    c1 = pit.factor(base, "KL1")
    yr = base["date"].dt.year.to_numpy()
    q = pd.Series(base["rv"].to_numpy() / base["f"].to_numpy()).groupby(yr).transform("mean").to_numpy()
    return base, c1, q


def years_table(base: pd.DataFrame, c1: np.ndarray, qy: np.ndarray, w: str) -> pd.DataFrame:
    """По годам окна `w`: М17 КЛ0, КЛ1, оракула; средние множитель КЛ1, σ̂² КЛ1, y/F и ln(y/F) (смещение)."""
    kl1, orc = base.assign(f=base["f"] * c1), base.assign(f=base["f"] * qy)
    L = evalu.window(evalu.pair_L([base], [kl1]), S.H, w).merge(base[["date", "ticker"]].assign(c1=c1, qy=qy, r=base["rv"] / base["f"]), on=["date", "ticker"])
    Lo = evalu.window(evalu.pair_L([base], [orc]), S.H, w)
    L["o"] = Lo["a"].to_numpy()
    rows = []
    for y in [y for y in YEARS if y in set(L["year"])]:
        g = L[L["year"] == y]
        rows.append({"window": w, "year": y, "n": len(g), "M17_KL0": _m17(L, "b", [y]), "M17_KL1": _m17(L, "a", [y]), "M17_oracle": _m17(L, "o", [y]),
                     "c_KL1": g["c1"].mean(), "sigma2_KL1": float(np.mean(2 * np.log(g["c1"]))), "mean_yF": g["r"].mean(), "mean_ln_yF": float(np.log(g["r"]).mean())})
    t = pd.DataFrame(rows)
    t["KL1_vs_KL0_pct"] = (t["M17_KL1"] / t["M17_KL0"] - 1) * 100
    t["oracle_vs_KL0_pct"] = (t["M17_oracle"] / t["M17_KL0"] - 1) * 100
    return t


def cuts_table(base: pd.DataFrame, c1: np.ndarray, qy: np.ndarray) -> pd.DataFrame:
    """М17 КЛ0, КЛ1 и оракула (c года) в срезах окон: вклад 2020 и 2022 в итог."""
    L = evalu.pair_L([base], [base.assign(f=base["f"] * c1)])
    L["o"] = evalu.pair_L([base], [base.assign(f=base["f"] * qy)])["a"].to_numpy()
    rows = []
    for name, ys in CUTS:
        Lw = evalu.window(L, S.H, "dev") if name.startswith("dev") else L
        a, b, o = _m17(Lw, "a", ys), _m17(Lw, "b", ys), _m17(Lw, "o", ys)
        rows.append({"cut": name, "M17_KL0": b, "M17_KL1": a, "M17_oracle": o, "KL1_vs_KL0_pct": (a / b - 1) * 100, "oracle_vs_KL0_pct": (o / b - 1) * 100})
    return pd.DataFrame(rows)


def build() -> dict:
    base, c1, qy = frames()
    ys = pd.concat([years_table(base, c1, qy, "dev"), years_table(base, c1, qy, "full")], ignore_index=True)
    return {"analiz_years.csv": ys, "analiz_cuts.csv": cuts_table(base, c1, qy)}


def _csv(df: pd.DataFrame) -> str:
    return df.to_csv(index=False, float_format="%.6f", lineterminator="\n")


def main(argv: list) -> int:
    if argv not in (["--write"], ["--check"]):
        print("флаги: --write | --check")
        return 2
    T = build()
    if argv == ["--write"]:
        S.DOCS.mkdir(parents=True, exist_ok=True)
        for n, df in T.items():
            (S.DOCS / n).write_text(_csv(df), encoding="utf-8")
        return 0
    ok = all((S.DOCS / n).exists() and (S.DOCS / n).read_text(encoding="utf-8") == _csv(df) for n, df in T.items())
    print("OK" if ok else "РАСХОЖДЕНИЕ analiz_*.csv с пересчётом")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
