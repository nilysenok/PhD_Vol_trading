"""Проверка сдвига Д1 входных рядов листа (первая строка журнала листа): `docs/plany/lgbm/gipotezy_h5_r7/tablitsy/SDVIG.csv` и разбор `SDVIG_RAZBOR.csv`.

Признак u_d (после выравнивания PIT на закрытие d) сопоставляется с целевой величиной: corr(u_d, T_{d+k}), k = −2…+1 сессий панели (как `models_v2/s10/hp_shift.py`).
Две цели: (А) рыночная ln RV дня — среднее по бумагам ln rv (факт) дня d (связанная величина для плоского профиля); (Б) цель h5 — среднее по бумагам ln RV(t+5) пар даты d.
Две формы: уровень и приращение (Δu_d против ΔT_{d+k}). Строка ok: пик |corr| не в будущем — argmax k ≤ 0 либо превышение пика над |corr(k = 0)| не больше допуска max(ε, 2/√n), ε = 0,01 (плоский профиль,
`testy.md` п. 4), 2/√n — шум (как `hp_shift.verdict`). Признак проходит, если ok во всех четырёх строках. В расчёт входит признак, прошедший и корреляционную Д1, и усечение:
значение на d не меняется, если отрезать все входы после d (у ряда со сдвигом 1 — начиная с d: строки источника строго раньше d), на 40 датах (seed объявлен) — прямое доказательство отсутствия заглядывания.
Не прошедший корреляционную Д1 в расчёт не входит, даже если пик объясним (разложение премии на внешнюю и реализованную части — описательно, `decomposition`). Файлов не пишет (запись — `checks.run_sdvig`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.lgbm_h5b import market
from models_v2.gl3v.lgbm_h5v import ext, spec

ARTIFACT = {"prem5": "M5", "prem22": "M22"}  # премия → ряд реализованной части (M_w), входящий с коэффициентом −0,5 (разложение, описательно)
N_TRUNC, TRUNC_SEED = 40, 20261205


def market_target(P: pd.DataFrame, col: str = "rv") -> pd.Series:
    """Среднее по бумагам ln(col) на дату (бумаг ≥ 12, как `lgbm_h5b.market`); col > 0."""
    if (P[col] <= 0).any():
        raise ValueError("rv ≤ 0 — ln не определён")
    g = np.log(P[col]).groupby(P["date"])
    return g.mean().where(g.count() >= 12)


def target_h5(pr: pd.DataFrame) -> pd.Series:
    """Среднее по бумагам ln(y) пар даты d (y — RV в t⁺, цель h5)."""
    g = pd.Series(np.log(pr["y"].to_numpy(float) + 1e-10), index=pr["date"].to_numpy()).groupby(level=0)
    return g.mean().where(g.count() >= 12)


def corr_k(u: pd.Series, T: pd.Series) -> dict:
    """{k: corr(u_d, T_{d+k})} по сессиям индекса u (парные полные наблюдения)."""
    return {k: float(u.corr(T.reindex(u.index).shift(-k))) for k in spec.KS}


def verdict(c: dict, n: int) -> dict:
    """argmax |corr|, разрыв пика над k = 0, допуск и ok (пик не в будущем сверх допуска)."""
    a = {k: abs(v) for k, v in c.items() if np.isfinite(v)}
    if len(a) < len(spec.KS):
        return {"argmax k": None, "разрыв": float("nan"), "допуск": float("nan"), "ok": False}
    k = max(a, key=a.get)
    gap, tol = a[k] - a[0], max(spec.EPS_SDVIG, 2.0 / np.sqrt(n))
    return {"argmax k": int(k), "разрыв": float(gap), "допуск": float(tol), "ok": bool(k <= 0 or gap <= tol)}


def rows_for(name: str, u: pd.Series, targets: dict, src: str, shift: int) -> list:
    out = []
    for form, x, f in (("уровень", u, lambda t: t), ("приращение", u.diff(), lambda t: t.diff())):
        for tn, T in targets.items():
            c, n = corr_k(x, f(T)), int((x.notna() & f(T).reindex(x.index).notna()).sum())
            out.append({"признак": name, "источник": src, "сдвиг, сессий": shift, "форма": form, "цель": tn, "n": n, **{f"corr k={k:+d}": c[k] for k in spec.KS}, **verdict(c, n)})
    return out


def table(P: pd.DataFrame, pr: pd.DataFrame, T: pd.DataFrame) -> pd.DataFrame:
    """Таблица Д1 для всех признаков `T` (по датам панели): 4 строки на признак (2 формы × 2 цели) и столбец «проходит» (все четыре ok)."""
    targets = {"А: ln RV рынка дня d+k": market_target(P), "Б: ln RV(t⁺) цели h5": target_h5(pr)}
    rows = []
    for f in T.columns:
        src = spec.FEAT_SRC[f]
        rows += rows_for(f, T[f], targets, src, spec.SERIES[src][3])
    df = pd.DataFrame(rows)
    df["проходит"] = df.groupby("признак")["ok"].transform("all")
    return df


def truncate(P: pd.DataFrame, R: dict, d: pd.Timestamp) -> tuple:
    """Входы, известные на закрытие d: панель ≤ d; источник со сдвигом 0 — строки ≤ d, со сдвигом 1 — строки строго раньше d."""
    return P[P["date"] <= d], {n: (s[s.index <= d] if spec.SERIES[n][3] == 0 else s[s.index < d]) for n, s in R.items()}


def truncation_problems(P: pd.DataFrame, R: dict, T: pd.DataFrame, n: int = N_TRUNC, table_fn=ext.feature_table) -> list:
    """Признаки, значение которых на d меняется после усечения входов по d (на n датах панели с 2016 года, seed объявлен); пусто = заглядывания нет."""
    dates = [d for d in T.index if d >= pd.Timestamp("2016-01-01")]
    pick = np.random.default_rng(TRUNC_SEED).choice(len(dates), size=min(n, len(dates)), replace=False)
    bad = set()
    for i in sorted(pick):
        d = dates[i]
        Pt, Rt = truncate(P, R, d)
        a, b = table_fn(Pt, Rt).loc[d], T.loc[d]
        bad |= {f for f in T.columns if not (a[f] == b[f] or (np.isnan(a[f]) and np.isnan(b[f])))}
    return sorted(bad)


def decomposition(P: pd.DataFrame, T: pd.DataFrame) -> dict:
    """Описательно (решения не меняет): corr на k = +1 приращения премии к ΔM_{d+1} и его частей — внешней (Δ ln RVI) и реализованной (−0,5·ΔM_w); где сидит пик k = +1."""
    S, M = market.level_frame(P)[1], market_target(P).diff()
    out = {}
    for f, c in ARTIFACT.items():
        ext_part, real_part = T["lnrvi"].diff(), (-0.5 * S[c]).diff()
        out[f] = {k: corr_k(x, M)[1] for k, x in (("премия", T[f].diff()), ("внешняя часть Δ ln RVI", ext_part), ("реализованная часть −0,5·ΔM", real_part))}
    return out


def razbor(P: pd.DataFrame, pr: pd.DataFrame, T: pd.DataFrame, R: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Решение по каждому признаку: усечение выполнено (заглядывания нет — условие всем) и Д1 по корреляции пройдена; «в расчёт» — оба условия, пик, объяснённый «на глаз», признак не спасает."""
    trunc, bad, dec, rows = set(truncation_problems(P, R, T)), set(df.loc[~df["проходит"], "признак"]), decomposition(P, T), []
    for f in T.columns:
        d = dec.get(f, {})
        rows.append({"признак": f, "Д1 по корреляции пройдена": f not in bad, "усечение: значение на d не меняется (40 дат)": f not in trunc,
                     "corr k=+1 приращения, цель А": d.get("премия", float("nan")), "из них внешняя часть": d.get("внешняя часть Δ ln RVI", float("nan")), "из них реализованная часть": d.get("реализованная часть −0,5·ΔM", float("nan")),
                     "в расчёт": bool(f not in trunc and f not in bad)})
    return pd.DataFrame(rows)


def blocked(rz: pd.DataFrame) -> list:
    """Признаки вне расчёта (усечение нарушено или Д1 по корреляции не пройдена)."""
    return sorted(rz.loc[~rz["в расчёт"], "признак"])
