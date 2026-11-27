"""Цикл 1 гибрида: итог F, контроли C1 / C2, абляции, V1c, статистика (Холм по 9, DSR-аналог для потерь).

- C1 (к1): расширяющееся среднее ln RV бумаги (даты ≤ d) × множитель L1 по закрытым парам, без каналов.
- C2 (к2): 19 перестановок состояний блоками по 22 строки внутри бумаги (seed 1…19, без np.roll, все столбцы состояний — одним индексом);
  спецификация цепочки зафиксирована; p = (1 + #{D1_перест ≤ D1_F})/20, минимум 0,05.
- Абляции: F без ступени (ступени цепочки по порядку, ≤ 6), последующие ступени переобучаются на новой базе.
- DSR-аналог (Q-T4-2): t*_N = (1−γ)Φ⁻¹(1−1/N) + γΦ⁻¹(1−1/(N·e)), γ = 0,5772; «подтверждено» — p Холма-9 < 0,05 И t_NW ≥ t*_N.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats as sps

from models_v2.gl3v.common import evalq, reestr, stats
from models_v2.gl3v.t4 import c1_data as D, c1_ladder as LD, c1_stage as S
from models_v2.gl3v.t4 import v1_rule as V

BLOCK, N_PERM = 22, 19
EULER = 0.5772156649015329


def v1c(fr, ch: dict) -> tuple:
    """V1c (F1): ML = лучший из X, L по валидации Y−1, w по сетке 0…0,60, очистка t⁺ ≤ 31.12.(Y−1), зажим 0,05–0,55; шаг 2017 — среднее X, L при w = 0,20."""
    mk = lambda lf: pd.DataFrame({"date": fr["date"], "ticker": fr["ticker"], "rv_actual": fr["y"], "rv_pred": np.exp(lf), "year": fr["date"].dt.year})  # noqa: E731
    f3 = {"har": mk(ch["H"]), "xgboost": mk(ch["X"]), "lightgbm": mk(ch["L"])}
    test = {Y: V.align3(*(f3[m][f3[m]["year"] == Y] for m in V.MODELS)) for Y in D.DEV_YEARS}
    val = {Y: test[Y - 1] for Y in D.DEV_YEARS if Y > 2017}
    out, log = V.run(test, {**val, 2017: None}, tp=fr.set_index(["date", "ticker"])["tp"], default="mean")
    out = out.set_index(["date", "ticker"]).reindex(pd.MultiIndex.from_frame(fr[["date", "ticker"]]))
    if out["f"].isna().any():
        raise RuntimeError("V1c: ключи не совпали с кадром")
    return np.log(out["f"].to_numpy(float)), log


def c1_control(fr, steps, hist: dict) -> np.ndarray:
    """к1: lf0 = среднее ln RV бумаги по датам ≤ d; затем множитель L1 по закрытым парам (≥ 126 сессий)."""
    lf0 = np.full(len(fr), np.nan)
    for t, g in fr.groupby("ticker"):
        s = hist[t]
        m = np.log(s[s > 0]).expanding().mean()
        lf0[g.index] = m.reindex(pd.DatetimeIndex(g["date"]), method="ffill").to_numpy(float)
    if not np.isfinite(lf0).all():
        raise RuntimeError("C1: нет истории RV бумаги")
    return S.level(fr, steps, lf0, "l1", S.MIN_POOL)[0]


def block_perm(fr: pd.DataFrame, seed: int) -> np.ndarray:
    """Индекс перестановки: внутри бумаги строки (по дате) режутся на блоки по 22, порядок блоков перемешан, внутри блока сохранён."""
    rng, src = np.random.default_rng(seed), np.arange(len(fr))
    for _, g in fr.groupby("ticker"):
        ix = g.sort_values("date").index.to_numpy()
        blocks = [ix[i:i + BLOCK] for i in range(0, len(ix), BLOCK)]
        tail = [blocks.pop()] if len(blocks[-1]) != BLOCK else []  # неполный хвост остаётся последним, чтобы длины сохранились
        order = rng.permutation(len(blocks))
        src[ix] = np.concatenate([blocks[j] for j in order] + tail)
    return src


def c2_control(fr, steps, ch, b0, chain, top, d1_f: float) -> dict:
    """к2: 19 прогонов цепочки на блочно перемешанных состояниях."""
    cols = [c for c in LD.STATE_COLS if c in fr.columns] + ["rvc", "lg"]
    cols = [c for c in cols if c in fr.columns]
    d1s = []
    for sd in range(1, N_PERM + 1):
        src = block_perm(fr, sd)
        fp = fr.copy()
        for c in cols:
            fp[c] = fr[c].to_numpy()[src]
        lf = LD.chain_run(fp, steps, ch, b0, chain, None if top is None else top[src])
        d1s.append(D.d1_of(fr, lf))
    n_le = int(sum(d <= d1_f for d in d1s))
    return dict(d1_perm=d1s, n_le=n_le, p=(1 + n_le) / (N_PERM + 1))


def ablations(fr, steps, ch, b0, chain, top, d1_f: float) -> list:
    rows = []
    for nm in chain[:6]:
        lf = LD.chain_run(fr, steps, ch, b0, chain, top, drop=nm)
        d = D.d1_of(fr, lf)
        rows.append(dict(dropped=nm, d1=d, delta_pct=100 * (d / d1_f - 1)))
    return rows


def tstar(n: int) -> float:
    return float((1 - EULER) * sps.norm.ppf(1 - 1.0 / n) + EULER * sps.norm.ppf(1 - 1.0 / (n * np.e)))


def family(fr, f_lf, ch: dict, h: int) -> list:
    """F против каналов H, X, L (геометрическое среднее зёрен): DM Ньюи–Уэста, односторонний p в сторону «F лучше»."""
    L = evalq.align({"F": D.series(fr, f_lf), **{k: D.series(fr, ch[k]) for k in "HXL"}})
    out = []
    for k in "HXL":
        r = stats.dm(L, k, "F", h)
        out.append(dict(h=h, base=k, mean_diff=r["mean_diff"], t_nw=r["nw"]["t"], p1=r["nw"]["p1"], p2=r["nw"]["p2"], t_simple=r["simple"]["t"]))
    return out


def holm_rows(rows: list, n_prog: int) -> list:
    p = [r["p1"] for r in rows]
    h9, hn, ts = stats.holm(p, 9 if len(p) <= 9 else len(p)), stats.holm(p, max(n_prog, len(p))), tstar(n_prog)
    for r, a, b in zip(rows, h9, hn):
        r.update(p_holm9=float(a), p_holm_N=float(b), t_star_N=ts, N=n_prog, confirmed=bool(a < 0.05 and r["t_nw"] >= ts))
    return rows


def n_program() -> int:
    return reestr.n_program()
