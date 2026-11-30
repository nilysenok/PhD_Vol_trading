"""C11 В2 диагностики (arhitektor, лист Р7-ARH-V2, толкование (71)): общий кадр dev h22.

Только чтение сохранённых рядов и панели dev (t⁺ ≤ 2021-12-31, сторож); full, отложенная выборка, test_locked не читаются.
Числа — «потолок / просмотр» (до регистрации, не выбор). Пишет только в diag/out/ (свой каталог листа).

Кадр: ключ KAL HAR-J h22 (date = d, tp = t⁺ = строка бумаги d + 22, y = RV дня t⁺ — `common/data.py` `_add_targets`),
ряды ln F: HS22 (принятый гибрид C9), M22 (C8), P5½ (гибрид h5 C8 того же дня d), K (HAR-J FINAL КЛ0 h22),
состояние дня d из панели dev (`data.load("dev", features="mix")`): ln RV_d, ln RV^w, ln RV^m бумаги, рыночные ряды.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[6]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C10/diag"))
import c10_common as K  # noqa: E402

C = K.C
END = pd.Timestamp("2021-12-31")
OUT = HERE / "out"
MKT_COLS = ("close_RVI", "rv_RVI", "rv_IMOEX", "close_IMOEX", "rv_MOEXFN", "rv_MOEXOG")


def guard(df: pd.DataFrame) -> None:
    for c in ("date", "tp"):
        if c in df and pd.to_datetime(df[c]).max() > END:
            raise SystemExit(f"сторож dev: {c} > {END.date()}")


def panel_state() -> pd.DataFrame:
    """Панель dev: date, ticker, rv (дня d), rvx (RV ≤ 0 → последнее положительное, Д4), окна 5/22/66/252 бумаги, рыночные ряды."""
    p = K.panel()
    keep = ["date", "ticker", "rv"] + [c for c in MKT_COLS if c in p.columns]
    p = p[keep].sort_values(["ticker", "date"]).reset_index(drop=True)
    guard(p)
    bad = ~(p["rv"] > 0)
    p["rvx"] = p["rv"].where(~bad).groupby(p["ticker"]).ffill()
    g = p.groupby("ticker", sort=False)["rvx"]
    for n in (5, 22, 66, 252):
        p[f"rv{n}"] = g.transform(lambda s, n=n: s.rolling(n, min_periods=n).mean())
    return p


def market_state(p: pd.DataFrame) -> pd.DataFrame:
    """Рыночный фактор по датам d (только данные ≤ d): mf22 = среднее по бумагам ln RV^m (22 сессии); mf5, mf1 — 5 и 1 сессия;
    mfL = среднее ln RV за 252 сессии (долгий уровень рынка); ряды индексов; disp = разброс ln RV^m по бумагам."""
    q = p.dropna(subset=["rv22"]).copy()
    q["l1"], q["l5"], q["l22"], q["l252"] = (np.log(q[c]) for c in ("rvx", "rv5", "rv22", "rv252"))
    agg = q.groupby("date").agg(mf1=("l1", "mean"), mf5=("l5", "mean"), mf22=("l22", "mean"), mfL=("l252", "mean"),
                                disp=("l22", "std"), n=("l22", "size"))
    for c in MKT_COLS:
        if c in p.columns:
            agg[c] = p.groupby("date")[c].first()
    return agg.reset_index()


def frame() -> pd.DataFrame:
    """Ключ h22 dev + ряды гибрида + состояние бумаги и рынка дня d."""
    k = K.core(22)
    hy = K.hybrids(22, k)
    k["HS22"], k["M22"] = hy["HS22"], hy["M22"]
    k["P5"] = K.other_h(5, k, "hyb")
    k = k.rename(columns={"lk": "K"})
    p = panel_state()
    ms = market_state(p)
    st = p[["date", "ticker", "rvx", "rv5", "rv22", "rv66", "rv252"]]
    k = k.merge(st, on=["date", "ticker"], how="left", validate="one_to_one")
    k = k.merge(ms, on="date", how="left", validate="many_to_one")
    guard(k)
    return k.sort_values(["date", "ticker"]).reset_index(drop=True)


def wr(name: str, text: str) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / name).write_text(text)


class Log:
    """stdout + накопление текста для файла в diag/out/."""

    def __init__(self, name: str):
        self.name, self.buf = name, []

    def __call__(self, *a):
        s = " ".join(str(x) for x in a)
        print(s)
        self.buf.append(s)

    def save(self):
        wr(self.name, "\n".join(self.buf) + "\n")
