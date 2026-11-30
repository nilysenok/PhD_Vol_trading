"""K3 (arhitektor, лист Р8-K3, Ж-324 п. 3): общий кадр h22 для исследовательского сравнения MON и HS22′.

Только чтение сохранённых рядов; ничего не регистрирует, рядов не создаёт. Сторож: даты d и t⁺ < 2026-03-02
(отложенная выборка не читается), dev — t⁺ ≤ 2021-12-31. Функции QLIKE, М17 и DM — проекта (`T4/C9/diag/c9_common.py`,
STAT_CARD: свёртка по датам, NW Бартлетт, HLN, односторонний). Каналы гибрида — как `t4c7.inputs` (C7): X = `T2S2.K3`,
L = `T3c3.F3` (геом. среднее зёрен NOES), P5½ — гибрид h5 C8 дня d. MON = `T3c11.M22` (≡ `T3c7.MON`), геом. среднее зёрен.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "2"

import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(ROOT / "docs/otchety/gl3v/T4/C9/diag"))
import c9_common as C  # noqa: E402

LOCK = pd.Timestamp("2026-03-02")
DEV_END = pd.Timestamp("2021-12-31")
T3 = ROOT / "data/regen/gl3v/T3"
T4 = ROOT / "data/regen/gl3v/T4"
OUT = Path(__file__).resolve().parent / "out"
qlike, m17, dm = C.qlike, C.m17, C.dm


def guard(df: pd.DataFrame, name: str) -> None:
    for c in ("date", "tp"):
        if c in df and len(df) and pd.to_datetime(df[c]).max() >= LOCK:
            raise SystemExit(f"сторож: {name}: {c} ≥ {LOCK.date()} — отложенная выборка не читается")


def _seeds(stem: str, full: bool = False) -> pd.Series:
    """ln F — среднее ln f по зёрнам 42–44 (геометрический ансамбль), индекс (date, ticker)."""
    out = []
    for s in (42, 43, 44):
        f = pd.read_parquet(T3 / f"{stem}{'.full' if full else ''}.h22.s{s}.parquet")
        f["date"] = pd.to_datetime(f["date"])
        guard(f, stem)
        out.append(np.log(f.set_index(["date", "ticker"])["f"]))
    return pd.concat(out, axis=1).mean(axis=1)


def frame_full() -> pd.DataFrame:
    """Ключ full гибрида h22 (C9, 39 488 строк): date, ticker, tp, y, HS22 (lnf), M22 (lb0), P5 (lp5), lx, ll (C8);
    F3 (LightGBM h22, s0 = геом. зёрен); NOES и MON (только dev — full у MON нет). Строки с t⁺ ≥ 2026-03-02 — отказ."""
    h = pd.read_parquet(T4 / "T4C9H22.F.full_h22.parquet")
    for c in ("date", "tp"):
        h[c] = pd.to_datetime(h[c])
    guard(h, "T4C9H22")
    h = h.rename(columns={"lnf": "HS22", "lb0": "M22", "lp5": "P5"})
    c8 = pd.read_parquet(T4 / "T4C8H22.F.full_h22.parquet", columns=["date", "ticker", "lnf", "lx", "ll"])
    c8["date"] = pd.to_datetime(c8["date"])
    h = h.merge(c8.rename(columns={"lnf": "M22c8"}), on=["date", "ticker"], how="left", validate="one_to_one")
    f3 = pd.read_parquet(T3 / "T3c3.F3.full.h22.s0.parquet")
    f3["date"] = pd.to_datetime(f3["date"])
    guard(f3, "T3c3.F3.full")
    f3 = f3.rename(columns={"rv": "y_f3"})
    f3["F3"] = np.log(f3["f"])
    h = h.merge(f3[["date", "ticker", "F3", "y_f3"]], on=["date", "ticker"], how="left", validate="one_to_one")
    mon = _seeds("T3c11.M22").rename("MON").reset_index()
    noes = _seeds("T3c3.NOES").rename("NOES").reset_index()
    h = h.merge(mon, on=["date", "ticker"], how="left", validate="one_to_one")
    h = h.merge(noes, on=["date", "ticker"], how="left", validate="one_to_one")
    # HS22′ = ⅔·(½ ln X + ½ ln L_MON) + ⅓ ln P5½ (как C8 M22 и C9 HS22, канал L заменён на MON) — только там, где есть MON
    h["HS22p"] = 2 / 3 * (0.5 * h["lx"] + 0.5 * h["MON"]) + 1 / 3 * h["P5"]
    h["dev"] = h["tp"] <= DEV_END
    h = h.sort_values(["date", "ticker"]).reset_index(drop=True)
    # контроль «тот же уровень» (как ASY½L у V1): m̄_d = среднее (ln MON − ln F3) по 252 прошлым строкам бумаги (даты < d;
    # прогноз MON дня d' выпущен в d', значит известен к d); первая строка бумаги — 0. Только там, где есть MON (dev).
    h["dmon"] = h["MON"] - h["F3"]
    h["mbar"] = h.groupby("ticker")["dmon"].transform(lambda s: s.shift(1).rolling(252, min_periods=1).mean()).fillna(0.0)
    h.loc[h["MON"].isna(), "mbar"] = np.nan
    h["F3L"] = h["F3"] + h["mbar"]
    h["HS22L"] = h["HS22"] + h["mbar"] / 3
    return h


def windows(h: pd.DataFrame) -> dict:
    """Окна сравнения: маски по строкам ключа."""
    d, tp = h["date"], h["tp"]
    return {
        "dev (t⁺ ≤ 2021)": h["dev"].to_numpy(),
        "стресс 2020-02…04 по d (изученный период)": ((d >= "2020-02-01") & (d <= "2020-04-30")).to_numpy(),
        "стресс 2020: t⁺ в 2020-02…04 (изученный период)": ((tp >= "2020-02-01") & (tp <= "2020-04-30")).to_numpy(),
        "dev без d в 2020-02…04": (h["dev"] & ~((d >= "2020-02-01") & (d <= "2020-04-30"))).to_numpy(),
        "full 2017–2025 (просмотр)": np.ones(len(h), bool),
        "2022–2025, t⁺ ≥ 2022-01-01 (просмотр)": (tp >= "2022-01-01").to_numpy(),
        "кризис 2022-02…03 по d (просмотр)": ((d >= "2022-02-01") & (d <= "2022-03-31")).to_numpy(),
    }


def cmp(h: pd.DataFrame, mask: np.ndarray, base: str, alt: str) -> dict | None:
    """Δ % к базе (плюс — alt лучше), DM STAT_CARD (h = 22). None — если у одной из сторон нет ряда в окне."""
    k = h.loc[mask].reset_index(drop=True)
    if k[[base, alt]].isna().any().any() or len(k) == 0:
        return None
    y = k["y"].to_numpy()
    lb, la = qlike(y, k[base].to_numpy()), qlike(y, k[alt].to_numpy())
    mb, ma = m17(k, lb), m17(k, la)
    r = dm(k, la, lb, 22)
    yrs = k["date"].dt.year.to_numpy()
    yd = {int(v): round(100 * (1 - m17(k, la, yrs == v) / m17(k, lb, yrs == v)), 2) for v in sorted(set(yrs))}
    tk = k["ticker"].to_numpy()
    nt = int(sum(la[tk == t].mean() < lb[tk == t].mean() for t in np.unique(tk)))
    return dict(base=base, alt=alt, n=len(k), dates=int(k["date"].nunique()), m17_base=round(mb, 4), m17_alt=round(ma, 4),
                adv_pct=round(100 * (1 - ma / mb), 2), tickers=nt, years=yd, **r)


def write_out(name: str, lines: list) -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.txt").write_text("\n".join(str(x) for x in lines) + "\n", encoding="utf-8")
