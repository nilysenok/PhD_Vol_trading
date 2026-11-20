"""Тестировщик KT (Ж-301, раздел K): помощники для `tests/test_s18_dre_power*.py` (тестов здесь нет).
- `P` — `models_v2.s18.dre_power`; мутанты: `DREKT_MUT_DIR` — каталог с копией `dre_power.py` (вне дерева; модуль грузится под тем же именем).
- Оракулы на math/numpy без кода под тестом: `Phi`, `Phiinv` (бисекция), `nw_var` (Бартлетт, лаг ceil(4(n/100)^(2/9))), `columns_oracle`.
- `syn_load(tmp)` — подмена `P.load`: 2198 дат, ряды потерь, активный хвост 1549; `fake_ps` — CHECKPOINT/ALL_TRIALS-заглушки; `snap` — sha+mtime."""
import hashlib
import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PKG, NAME, MUT = "models_v2.s18", "dre_power", os.environ.get("DREKT_MUT_DIR")


def _load():
    importlib.import_module(PKG)
    if MUT:
        spec = importlib.util.spec_from_file_location("%s.%s" % (PKG, NAME), Path(MUT) / (NAME + ".py"))
        m = importlib.util.module_from_spec(spec)
        sys.modules["%s.%s" % (PKG, NAME)] = m
        setattr(sys.modules[PKG], NAME, m)
        spec.loader.exec_module(m)
    return importlib.import_module("%s.%s" % (PKG, NAME))


P = _load()
from models_v2.s18 import a_eval_stat as S  # noqa: E402
from models_v2.s18 import w1_eval_cfg as C  # noqa: E402
from models_v2.s18 import w15_eval as E  # noqa: E402

W9, DRE, DRR = P.W9, P.DRE, P.DRR


def Phi(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def Phiinv(p: float) -> float:
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if Phi(mid) < p else (lo, mid)
    return 0.5 * (lo + hi)


def nw_var(d) -> tuple:
    """(σ²_LR, lag) — Бартлетт: γ_l = Σ u_t u_{t−l}/n, веса 1 − l/(lag+1)."""
    d = np.asarray(d, float)
    n = len(d)
    lag, u = int(math.ceil(4.0 * (n / 100.0) ** (2.0 / 9.0))), d - d.mean()
    return float((u * u).sum()) / n + 2 * sum((1 - l / (lag + 1)) * float((u[l:] * u[:-l]).sum()) / n for l in range(1, lag + 1)), lag


def columns_oracle(L: dict, thr: float = 0.03) -> tuple:
    h1 = L[W9] - L[DRE]
    c = {"H1": h1, "H2": L[DRR] - L[DRE], "GK2": h1 - thr * L["K2"], "GK3": h1 - thr * L["K3"], "Gavg": h1 - thr * (L["K2"] + L["K3"]) / 2}
    b = {"H1": L[W9], "H2": L[DRR], "GK2": L["K2"], "GK3": L["K3"], "Gavg": (L["K2"] + L["K3"]) / 2}
    return c, b


def tp2198() -> pd.DatetimeIndex:
    d = pd.bdate_range("2018-01-04", "2026-11-10")
    drop = len(d) - 2198
    keep = np.ones(len(d), bool)
    cand = [i for i in range(1, len(d) - 1) if d[i] != E.DAY]
    for i in cand[:: len(cand) // drop][:drop]:
        keep[i] = False
    out = d[keep]
    assert len(out) == 2198 and out[0] == d[0] and out[-1] == d[-1] and (out == E.DAY).sum() == 1
    return out


def syn_series(seed: int = 3) -> tuple:
    """(L, tp, act): DRe лучше W9 на активном хвосте (1549 дат), на день 24.02.2022 — крупный выброс; K2, K3 — иные уровни (разные q)."""
    tp, r = tp2198(), np.random.default_rng(seed)
    n = len(tp)
    base = r.gamma(3.0, 0.07, n) + 0.05
    act = np.zeros(n, bool)
    act[n - 1549:] = True
    w9 = base
    dre = np.where(act, base * (1 - 0.01 + 0.05 * r.standard_normal(n)), base)
    dre = np.abs(dre) + 1e-3
    drr = np.abs(base * (1 + 0.003 + 0.05 * r.standard_normal(n))) + 1e-3
    k2, k3 = base * (1.04 + 0.05 * r.standard_normal(n)), base * (1.5 + 0.1 * r.standard_normal(n))
    L = {DRE: dre, DRR: drr, W9: w9, "K2": np.abs(k2) + 1e-3, "K3": np.abs(k3) + 1e-3}
    i = int(np.flatnonzero(tp == E.DAY)[0])
    L[DRE][i] *= 1.5          # выброс умеренный: при ×5 бутстрап-распределение средней перекошено и размер теста уходит от номинала (проверено 20.11, см. отчёт)
    return L, tp, act


def fake_ps(tmp: Path):
    ps = C.Paths(root=tmp, wave=E.WAVE)
    ps.ckpt.parent.mkdir(parents=True, exist_ok=True)
    ps.ckpt.write_text('{"S.W15.DR.registered": {"n": 1091}}', encoding="utf-8")
    ps.trials.write_text("id,n\nx,1\n", encoding="utf-8")
    return ps


def snap(paths) -> dict:
    return {str(p): (hashlib.sha256(Path(p).read_bytes()).hexdigest(), Path(p).stat().st_mtime_ns) for p in sorted(paths) if Path(p).is_file()}


def val(df: pd.DataFrame, kind, sample, claim, scen, alpha, n) -> float:
    k = "%s|%s|%s|%s|%s|%s" % (kind, sample, claim, scen, "" if alpha is None else "%g" % alpha, n)
    return float(df.loc[df["key"] == k, "value"].iloc[0])
