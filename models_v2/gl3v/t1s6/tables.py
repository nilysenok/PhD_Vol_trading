"""T1S6: решение (42) против точной и справочно против T1S4.h5.Cjfe; устойчивость (87); вклад MTLR; контроль CjgP (описание, решение — только (42)); full. Чистые функции от кадров."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import m17
from models_v2.gl3v.common.m17_table import WINDOWS
from models_v2.gl3v.stat import core
from models_v2.gl3v.t1s import s_tables as TB
from models_v2.gl3v.t1s2 import s2_tables as T2
from models_v2.gl3v.t1s4 import s4_tables as T4

from . import calc as C, spec as S

SP = S.Spec()


def cjfe_frame(window: str = "dev", kl: str = "KL1") -> pd.DataFrame:
    """Ряд T1S4.h5.Cjfe (читается, не пересчитывается)."""
    from models_v2.gl3v.t1s4 import s4_spec as S4
    return pd.read_parquet(S4.series_path("Cjfe", kl, window, S.H))


def m17_dev(sel: pd.DataFrame, h: int = S.H) -> float:
    """М17 dev ряда на строках, общих с точной (та же мера, что `m17_simple` правила (42))."""
    L = core.pair_losses([sel], TB.exact_frames(h, "dev"), h, "dev")
    return float(m17.m17(m17.per_ticker(L, ["a", "b"], sorted(L["year"].unique())))["a"])


def mtlr_share(sel: pd.DataFrame, h: int = S.H) -> dict:
    """Вклад MTLR в суммарную по бумагам разность QLIKE против точной (> 0 — ряд хуже), % от суммы разностей; прочие бумаги — максимум по модулю."""
    L = core.pair_losses([sel], TB.exact_frames(h, "dev"), h, "dev")
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    d = tk["a"] - tk["b"]
    return {"mtlr_diff": float(d["MTLR"]), "sum_diff": float(d.sum()), "mtlr_share_pct": float(100.0 * d["MTLR"] / d.sum()) if d.sum() != 0 else float("nan")}


def step_row(kl: str, sel: pd.DataFrame, sp: S.Spec = SP) -> dict:
    """Строка кандидата: (42) против точной (решение) и справочно против Cjfe + КЛ1; устойчивость (87); сложность (43); вклад MTLR."""
    ex = T4.decide_vs(sel, TB.exact_frames(S.H, "dev"), S.H)
    cj = T4.decide_vs(sel, [cjfe_frame()], S.H)
    return {"cand": S.NAME, "h": S.H, "selected_kl": kl, "params": S.n_params(sp, kl), "slopes": S.n_slopes(sp), "features": S.n_slopes(sp), "jump": True, "het": "pool",
            "refits": 9, **ex, **T2.stability(sel, S.H, "dev"), **mtlr_share(sel),
            **{f"cjfe_{k}": cj[k] for k in ("m17_exact", "loss_pct", "upper90_pct", "cond_a", "cond_b", "passed")}}


def perm_control(p: pd.DataFrame, lvl: np.ndarray, m17_cjg: float, seed: int = S.SEED_PERM, n: int = S.N_PERM) -> tuple:
    """CjgP: n реализаций перестановки m между бумагами внутри года; для каждой — КЛ по (24) на её ряде и М17 dev. p = (1 + k)/(n + 1), k — реализаций не хуже Cjg (описание)."""
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(n):
        base = C.frame(C.base_forecast(p, "m", S.H, "dev", C.permute_level(p, lvl, rng)))
        pick, _, sel = C.select(base, S.H, S.KLS)
        rows.append({"rep": r, "kl": pick, "m17": m17_dev(sel)})
    k = sum(x["m17"] <= m17_cjg for x in rows)
    return rows, {"k": k, "n": n, "p": (1 + k) / (n + 1), "m17_cjg": m17_cjg, "m17_min": min(x["m17"] for x in rows), "m17_mean": float(np.mean([x["m17"] for x in rows]))}


def kappa_by_step(p: pd.DataFrame, lvl: np.ndarray) -> list:
    """κ̂ модели каждого шага переобучения (годы 2017–2021 dev)."""
    return [{"step": y, "kappa": C.kappa(p, S.H, y, lvl)} for y in range(2017, 2022)]


def by_year_ticker(sel: pd.DataFrame, h: int = S.H) -> tuple:
    """Годы (М17) и бумаги (QLIKE) dev: ряд и точная."""
    L = core.pair_losses([sel], TB.exact_frames(h, "dev"), h, "dev")
    yr, _ = m17.m17_by_year(L, ["a", "b"], WINDOWS["dev"])
    tk = m17.per_ticker(L, ["a", "b"], WINDOWS["dev"])
    return ([{"year": int(y), "m17": float(yr.loc[y, "a"]), "m17_exact": float(yr.loc[y, "b"])} for y in yr.index],
            [{"ticker": t, "qlike": float(tk.loc[t, "a"]), "qlike_exact": float(tk.loc[t, "b"])} for t in tk.index])


def full_row(kl: str, sel: pd.DataFrame) -> tuple:
    r, y, t = T2.full_row(S.NAME, S.H, kl, sel)
    return r, y, t
