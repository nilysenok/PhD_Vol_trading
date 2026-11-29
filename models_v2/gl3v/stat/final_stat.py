"""Итоговая статистика (Р4-DMF, `DMF_CARD.md`): пара «новая против базы» — DM на D_t (`core`), p бутстрапа и 95 % интервал Δ одним проходом, Холм по объявленному семейству, статусы.

Определения ряда D_t, лага, HLN, бутстрапа — из `STAT_CARD.md` (не меняются). Δ, % = 100·(1 − М17_новой/М17_базы): положительная — новая лучше.
Направление теста одностороннее «новая лучше» (`core.dm_from_d`); двусторонний p не используется.
"""
from __future__ import annotations

import numpy as np

from ..common import stats
from . import boot, core

FAMILIES = {"main": 9, "extended": 9, "new_old": 12, "recommended": 9, "reserve": 1}  # объявленное число гипотез семейства (DMF_CARD §3); recommended — Р5-FIXV, (98): отдельный Холм, m = 9; reserve — Р5-FIXR7, (109): одна справочная строка h5 (гибрид против резерва HAR-C), статуса гипотезы не даёт
ALPHA = 0.05
CI_PCT = (2.5, 97.5)  # 95 % двусторонний интервал Δ
NO_DATA = "недостаточно данных"
STATUS = ("не подтверждена", "подтверждена частично", "подтверждена по принятому критерию")


def boot_p_ci(L, h: int, B: int = boot.B_MAIN, seed: int = boot.SEED) -> dict:
    """p бутстрапа (как `boot.boot_m17`: центрированное, одностороннее) и процентильный интервал Δ, % на тех же повторных выборках."""
    obs = float(core.d_series(L).mean())
    dstar, lam = [], []
    for ds, la in boot.resample(L, h, B, seed):
        dstar.append(ds)
        lam.append(la)
    dstar, lam = np.concatenate(dstar), np.concatenate(lam)
    ok = np.isfinite(lam)
    lo, hi = np.percentile(-lam[ok], CI_PCT)  # Δ* = −Λ*
    return {"p_boot": (1.0 + float(np.sum(dstar - obs >= obs))) / (len(dstar) + 1.0), "ci_lo": float(lo), "ci_hi": float(hi), "n_invalid": int((~ok).sum())}


def pair_stats(L, h: int, B: int = boot.B_MAIN) -> dict:
    """DM (45), бутстрап и интервал на таблице потерь пары; вырожденный ряд (D_t ≡ 0) — p = 1, интервал [0; 0]."""
    r = core.dm_m17([], [], h, L=L)
    out = {"T": r["T"], "lag": r["lag"], "m17_new": r["m17_a"], "m17_base": r["m17_b"], "delta_pct": r["rel_pct"], "dm_hln": r["dm_hln"], "p1": r["p1"],
           "sum_check": core.sum_check(L), "n_rows": len(L)}
    if r["degenerate"]:
        return out | {"p_boot": 1.0, "ci_lo": 0.0, "ci_hi": 0.0, "note": "ряды тождественны: D_t ≡ 0, тест не определён, p = 1"}
    return out | boot_p_ci(L, h, B)


def holm_decl(p: list, family: str) -> np.ndarray:
    """Холм с m = объявленное число гипотез семейства (не число строк таблицы, не все 18/30); больше m p — ошибка."""
    m = FAMILIES[family]
    if len(p) > m:
        raise ValueError(f"в семействе {family} объявлено {m} гипотез, передано {len(p)}")
    return stats.holm(np.asarray(p, dtype=float), m)


def status_of(p_holm: float, p_boot: float) -> str:
    """Статус по (45): оба p < 0,05 — подтверждена; один — частично; иначе не подтверждена (NaN не проходит)."""
    return STATUS[int(p_holm < ALPHA) + int(p_boot < ALPHA)]


def adjust(rows: list) -> None:
    """Холм по каждому семейству и окну для DM-p и бутстрап-p; строки без ряда (нет `p1`) в поправку не входят, m остаётся объявленным."""
    for fam in FAMILIES:
        for w in sorted({r["window"] for r in rows}):
            ix = [i for i, r in enumerate(rows) if r["family"] == fam and r["window"] == w and "p1" in r]
            if not ix:
                continue
            ph = holm_decl([rows[i]["p1"] for i in ix], fam)
            pb = holm_decl([rows[i]["p_boot"] for i in ix], fam)
            for i, a, b in zip(ix, ph, pb):
                rows[i] |= {"p_holm": float(a), "p_boot_holm": float(b), "status_raw": status_of(float(a), rows[i]["p_boot"])}
