"""Строки таблиц dev: ступени (R2 (а)–(д) к своей базе), контроли карточек, вердикты. Метрики — `lgbm_h22a.verdict.metrics` (общие функции `common`); пороги карточек не двигаются."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import evalq
from models_v2.gl3v.lgbm_h22a import verdict as V
from models_v2.gl3v.lgbm_h22a.load import SEEDS
from models_v2.gl3v.lgbm_h22g import run
from models_v2.gl3v.lgbm_h22k import layer
from models_v2.gl3v.lgbm_h22k import window as W

PERM_P_MAX = 0.05  # карточки H22-16 / H22-18: p перестановки = (1 + число перестановок не хуже K1) / 20 ≤ 0,05


def m17q(D: pd.DataFrame, f, mask: np.ndarray | None = None) -> float:
    """М17 dev: среднее по бумагам от среднего QLIKE бумаги по строкам лет 2017–2021 (и mask)."""
    q = pd.Series(evalq.qlike(D["rv"].to_numpy(float), np.asarray(f, float)), index=D.index)
    m = D["yr"].between(2017, 2021).to_numpy() & (np.ones(len(D), bool) if mask is None else mask)
    return float(q[m].groupby(D["ticker"][m]).mean().mean())


def eff_mask(D, f, b, mask=None) -> float:
    """Эффект f к b по М17 на строках mask, % (плюс — f лучше)."""
    return 100 * (1 - m17q(D, f, mask) / m17q(D, b, mask))


def no_spike(D: pd.DataFrame) -> np.ndarray:
    """Строки, чья дата цели (из панели, как в диагностике) вне 2020-02…04."""
    return ~((D["tp"] >= W.SPIKE[0]) & (D["tp"] <= W.SPIKE[1])).to_numpy()


def cond_str(m: dict) -> str:
    return " ".join(f"({k}){'да' if v else 'нет' if v is False else 'н/п'}" for k, v in V.conditions(m).items())


def stage_row(D, SS: dict, rid: str, card: str, base: str, cand: str, seed_pairs: tuple, note: str = "") -> tuple:
    """(строка таблицы, метрики R2): кандидат против базы — М17, годы, бумаги, p DM, зёрна, эффект без дат цели 2020-02…04, условия."""
    m = V.metrics(D, SS, base, cand, seed_pairs)
    r = {"id": rid, "карточка": card, "база": base, "кандидат": cand, "M17_база": m["m17_base"], "M17_dev": m["m17_cand"], "эффект_%": m["gain_pct"]}
    r.update({f"эфф_{y}_%": g for y, g in zip(V.YEARS, m["year_gain_pct"])})
    r.update({"лет_лучше": m["years_better"], "худший_год_%": m["worst_year_pct"], "бумаг_лучше": m["tickers_better"], "p_DM": m["dm_nw_p1"],
              "зёрна_%": " / ".join(f"{g:+.3f}" for g in m["seed_gains"]), "эффект_без_t+_2020-02…04_%": eff_mask(D, SS[cand], SS[base], no_spike(D)),
              "условия": cond_str(m), "примечание": note})
    return r, m


def control_rows(D, SS: dict, base: str, k1: str, ev: pd.DataFrame, cal_dates, close, tp, gain: float, name: str) -> tuple:
    """Контроли карточки над базой base: дата ∓ / + сессий, 19 перестановок, задержка объявления. Возвращает (строки, ok): ok — каждый сдвиг хуже базы или даёт меньше ½ эффекта и p ≤ 0,05."""
    date, tk, b = D["date"].to_numpy("datetime64[ns]"), D["ticker"].to_numpy(), SS[base]
    g2of = lambda e: layer.g2_rows(date, tk, tp, e, close)  # noqa: E731
    rows, ok = [], True
    for k in W.SHIFTS:
        g = g2of(layer.shift_events(ev, cal_dates, k))
        SS[f"c{k}"] = layer.apply(b, g)
        e = V.metrics(D, SS, base, f"c{k}")["gain_pct"]
        ok &= e < V.HALF * gain
        rows.append({"контроль": f"{name}: дата гэпа {k:+d} сессий (g² тот же)", "эффект_%": e, "строк_с_поправкой": int((g > 0).sum()), "порог": f"< {V.HALF * gain:.3f} %", "выполнено": "да" if e < V.HALF * gain else "нет"})
    pm = [m17q(D, layer.apply(b, g2of(layer.permute_events(ev, cal_dates, s)))) for s in range(1, W.NPERM + 1)]
    mb, mk = m17q(D, b), m17q(D, SS[k1])
    p = (1 + sum(x <= mk for x in pm)) / (W.NPERM + 1)
    ok &= p <= PERM_P_MAX
    rows.append({"контроль": f"{name}: {W.NPERM} перестановок дат событий внутри года (зёрна 1…{W.NPERM})", "эффект_%": 100 * (1 - float(np.mean(pm)) / mb), "строк_с_поправкой": -1,
                 "порог": f"p ≤ {PERM_P_MAX}", "выполнено": "да" if p <= PERM_P_MAX else "нет",
                 "примечание": f"p = {p:.3f}; эффект перестановок от {100 * (1 - max(pm) / mb):+.3f} до {100 * (1 - min(pm) / mb):+.3f} %"})
    for k in W.DELAYS:
        g = g2of(layer.delay_announce(ev, cal_dates, k))
        SS[f"d{k}"] = layer.apply(b, g)
        rows.append({"контроль": f"{name}: объявление на {k} сессий позже (устойчивость)", "эффект_%": V.metrics(D, SS, base, f"d{k}")["gain_pct"], "строк_с_поправкой": int((g > 0).sum()),
                     "порог": "справочно", "выполнено": "справочно"})
    return rows, bool(ok)


def seed_pairs(base: str, cand: str) -> tuple:
    return tuple((f"{base}.{s}", f"{cand}.{s}") for s in SEEDS)
