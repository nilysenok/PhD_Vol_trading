"""W3-M (Ж-278 п. 3; карточка `docs/otchety/harj_struct/W3/M/CARD.md`): PIT-амплитуда поправки W1-A над S-RCK на уровне конечного прогноза.
Статус: DEVELOPMENT / HISTORICAL WALK-FORWARD, на изученной истории; не независимое подтверждение. S-RCK и W1-A1 — сохранённые ряды, только чтение, не пересчитываются.
Формула: δ = ln F₁ − ln F₀ (F₀ = S-RCK `R/rck.parquet`, F₁ = W1-A1 `W1/A/W1-A1.parquet`); F_d = F₀_d·exp(a_D·δ_d) (`amp_form` geo; при δ = 0 F = F₀ побитно).
a_D — первый торговый день D месяца (`x1_ya_walk.month_starts` по d): пул P_D = {j: t⁺_j ≤ D, δ_j ≠ 0} (`v6_1_wf.closed_rows`); |P_D| < N_MIN ⇒ A0;
иначе argmin_{a∈[A_LO, A_HI]} Σ_{P_D} ℓ(RV, F₀e^{aδ}), ℓ = `metrics.qlike`; производная g(a) = Σδ(1 − RV/F(a)) возрастает — граница или корень бисекцией (STEPS шагов).
API: `IDS`, `A0`, `N_MIN`, `A_LO`, `A_HI`, `STEPS`, `OUT`; `load_f() -> DataFrame(d, t_plus, F0, F1)` (без rv); `load_rv() -> ndarray` (rv `rck.parquet`; только в `run`);
`forecast(f0, f1, a) -> ndarray`; `grad(a, r, dl) -> float`; `fit_a(r, dl) -> float` (r = RV/F₀ пула, dl = δ пула); `walk(fr, rv, closed=closed_rows) -> dict(a, refit_D, n_pool)`;
`series(fr, rv) -> DataFrame(d, t_plus, rv, F, a, refit_D, n_pool, F0, F1)`; `guard(write)` — отказ до счёта и записи; `run(write=True)` — только после регистрации. Проверки — `wm_chk.py`.
Запуск: python3 -W ignore -m models_v2.s18.wm_amp --run | --check (= wm_chk --all)"""
from __future__ import annotations

import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from models_v2 import metrics as MT
from models_v2.s13.v6_1_wf import closed_rows
from models_v2.s16.x1_ya_walk import month_starts
from models_v2.s18 import w1_reg as WR

ROOT = Path(__file__).resolve().parents[2]
H = ROOT / "data/regen/harj_struct"
P0, P1 = H / "R/rck.parquet", H / "W1/A/W1-A1.parquet"
OUT = ROOT / "data/regen/harj_struct/W3/M"
IDS = ("W3-M1",)
A0, N_MIN, A_LO, A_HI, STEPS = 0.5, 252, 0.05, 0.95, 100
T_SHA = "09e01f40b0b7cad96605f3df411ccba151c7ecdaceac78b8b15114ea9523b5ca"


def _tsha(tp) -> str:
    return hashlib.sha256(("\n".join(pd.DatetimeIndex(tp).strftime("%Y-%m-%d")) + "\n").encode()).hexdigest()


def load_f() -> pd.DataFrame:
    """d, t_plus, F0, F1 — без колонки rv; отказ при расхождении дат рядов, sha t⁺ ≠ пакету, F ≤ 0 или не конечен."""
    a, b = (pd.read_parquet(p, columns=["d", "t_plus", "F"]) for p in (P0, P1))
    if len(a) != 2198 or not (a["d"].equals(b["d"]) and a["t_plus"].equals(b["t_plus"])) or _tsha(a["t_plus"]) != T_SHA:
        raise SystemExit("S-RCK / W1-A1: даты расходятся или sha t⁺ ≠ пакету — отказ")
    f0, f1 = a["F"].to_numpy(float), b["F"].to_numpy(float)
    if not (np.isfinite(f0).all() and np.isfinite(f1).all() and (f0 > 0).all() and (f1 > 0).all()):
        raise SystemExit("F концов не конечен или ≤ 0 — отказ")
    return pd.DataFrame(dict(d=a["d"], t_plus=a["t_plus"], F0=f0, F1=f1))


def load_rv() -> np.ndarray:
    return pd.read_parquet(P0, columns=["rv"])["rv"].to_numpy(float)


def forecast(f0, f1, a) -> np.ndarray:
    """F = F₀·exp(a·δ); a — скаляр или массив по строкам."""
    f0 = np.asarray(f0, float)
    return f0 * np.exp(np.asarray(a, float) * (np.log(np.asarray(f1, float)) - np.log(f0)))


def grad(a: float, r, dl) -> float:
    """∂/∂a Σ ℓ(RV, F₀e^{aδ}) = Σ δ·(1 − r·e^{−aδ}), r = RV/F₀."""
    return float(np.sum(dl * (1.0 - r * np.exp(-a * dl))))


def fit_a(r, dl) -> float:
    r, dl = np.asarray(r, float), np.asarray(dl, float)
    if grad(A_LO, r, dl) >= 0:
        return A_LO
    if grad(A_HI, r, dl) <= 0:
        return A_HI
    lo, hi = A_LO, A_HI
    for _ in range(STEPS):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if grad(mid, r, dl) < 0 else (lo, mid)
    return 0.5 * (lo + hi)


def walk(fr: pd.DataFrame, rv, closed=closed_rows) -> dict:
    """Помесячные a_D по закрытым парам (t⁺ ≤ D, δ ≠ 0); `closed(t_plus, D)` — индексы закрытых пар (подменяется мутантом в проверке)."""
    d, tp = pd.DatetimeIndex(fr["d"]), fr["t_plus"].to_numpy()
    f0, f1, rv = fr["F0"].to_numpy(float), fr["F1"].to_numpy(float), np.asarray(rv, float)
    dl = np.log(f1) - np.log(f0)
    pos = month_starts(d)
    a, ref, npool = np.full(len(d), np.nan), np.empty(len(d), "datetime64[ns]"), np.zeros(len(d), int)
    for s, e in zip(pos, pos[1:] + [len(d)]):
        D = d[s]
        j = np.asarray(closed(tp, D), int)
        j = j[dl[j] != 0]
        a[s:e] = A0 if len(j) < N_MIN else fit_a(rv[j] / f0[j], dl[j])
        ref[s:e], npool[s:e] = np.datetime64(D), len(j)
    return dict(a=a, refit_D=ref, n_pool=npool)


def series(fr: pd.DataFrame, rv) -> pd.DataFrame:
    w = walk(fr, rv)
    f0, f1 = fr["F0"].to_numpy(float), fr["F1"].to_numpy(float)
    F = forecast(f0, f1, w["a"])
    return pd.DataFrame(dict(d=fr["d"].to_numpy(), t_plus=fr["t_plus"].to_numpy(), rv=np.asarray(rv, float), F=F, a=w["a"], refit_D=w["refit_D"], n_pool=w["n_pool"], F0=f0, F1=f1))


def guard(write: bool = True) -> None:
    """Отказ ДО счёта и записи: строки W3-M* нет в реестре (реестр до прогона) или выходы уже есть (без перезаписи)."""
    for i in IDS:
        WR.require("M", i)
    have = sorted(p.name for p in OUT.rglob("*") if p.is_file()) if OUT.exists() else []
    if write and have:
        raise SystemExit("W3/M: выходы уже есть %s — перезапись отказана" % have)


def run(write: bool = True) -> pd.DataFrame:
    guard(write)
    fr = load_f()
    rv = load_rv()
    if not np.array_equal(rv, pd.read_parquet(P1, columns=["rv"])["rv"].to_numpy(float)):
        raise SystemExit("rv S-RCK ≠ rv W1-A1 — отказ")
    df = series(fr, rv)
    if write:
        OUT.mkdir(parents=True, exist_ok=True)
        t = OUT / (IDS[0] + ".parquet.tmp")
        df.to_parquet(t, index=False)
        t.replace(OUT / (IDS[0] + ".parquet"))
    return df


if __name__ == "__main__":
    if "--run" in sys.argv:
        t0 = time.time()
        run()
        print("W3-M: записано %s, %.1f с" % (IDS[0], time.time() - t0))
    elif "--check" in sys.argv:
        from models_v2.s18 import wm_chk
        sys.exit(wm_chk.main(["--all"]))
    else:
        raise SystemExit("укажите --run или --check")
