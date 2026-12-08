"""Правила Е (Z06, карточка К06): второй уровень — модель множителя к основе Б, обученная раз в год шагом вперёд.

Основа Б = D1 поверх A2: F = exp(среднее ln f трёх закрытых компонент) + g² на строках гэпа дня цели (строгое правило, как в круге 2; на h22 слой D1 пуст).
Признаки на дату d (19): ln f каждой компоненты − ln Б (3), ln Б, 15 признаков состояния из карточки; признака «бумага» нет.
Цель — y = rv/Б. Модель года Y обучена на строках с `tp` ≤ 31.12.(Y − 1) (`obuchenie` — единственное место решения «известно» для обучения),
применяется к строкам с датой прогноза в году Y; 2017 год — Б. Стандартизация (E1) — по строкам обучения.
- E1: f = Б·exp(β₀ + β·z), гамма-регрессия с логарифмической связью (`GammaRegressor`, потеря = QLIKE, ридж α = 1 на стандартизованных признаках);
  строки с неизвестным признаком — Б (подстановок нет).
- E2: бустинг на y с гамма-потерей (`LightGBM`, objective=gamma): 200 деревьев, глубина 3, шаг 0,03, лист ≥ 200 строк, доля строк 0,8, зёрна 42/43/44, среднее в логарифмах.
- E-ср = геометрическое среднее Б, E1 и E2. Контроль к2 — те же модели на признаках, сдвинутых внутри ряда бумаги на 250 строк циклически.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import GammaRegressor

from . import pravila_d as D

KOMP = ("harj", "lgbm", "xgb")
PRIZNAKI = ("s_ur22", "s_ur66", "s_ur252", "s_rang252", "s_skachok", "s_skachok_flag", "s_rynok", "s_rynok_otkl", "s_razbros",
            "dow_tp", "vyh_d", "vyh_tp", "cbr_okno", "cbr_dni_do", "div_s_okno")
IMENA_X = tuple(f"ln_{c}_B" for c in KOMP) + ("ln_B",) + PRIZNAKI
KOLONKI = ("ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb", "div_s_gap_tp", "div_s_g2") + PRIZNAKI
ALPHA_E1 = 1.0
ZERNA = (42, 43, 44)
PARAMS_E2 = dict(objective="gamma", n_estimators=200, max_depth=3, num_leaves=8, learning_rate=0.03, min_child_samples=200, subsample=0.8,
                 subsample_freq=1, n_jobs=1, deterministic=True, force_row_wise=True, verbose=-1)
PERVYJ_GOD = 2018
SDVIG_K2 = 250


def vhod(P: pd.DataFrame) -> pd.DataFrame:
    """Строки расчёта: колонки `KOLONKI`, порядок (бумага, дата) — сдвиг к2 и накопления опираются на него."""
    return P[list(KOLONKI)].sort_values(["ticker", "date"]).reset_index(drop=True)


def osnova(d: pd.DataFrame) -> np.ndarray:
    """Основа Б = D1 поверх A2 (круг 2): геометрическое среднее трёх компонент + g² на строках гэпа дня цели."""
    F = d[[f"f_{c}" for c in KOMP]].to_numpy(float)
    return D.d1(np.exp(np.log(F).mean(axis=1)), d["div_s_gap_tp"], d["div_s_g2"])


def priznaki(d: pd.DataFrame, B: np.ndarray) -> np.ndarray:
    """Матрица признаков на дату строки (n, 19) в порядке `IMENA_X`: известна на d, будущего не содержит."""
    lf, lB = np.log(d[[f"f_{c}" for c in KOMP]].to_numpy(float)), np.log(B)
    return np.column_stack([lf - lB[:, None], lB, d[list(PRIZNAKI)].to_numpy(float)])


def obuchenie(tp, god: int) -> np.ndarray:
    """Строки обучения модели года `god`: цель наступила не позже 31 декабря предыдущего года (tp ≤ 31.12.(god − 1))."""
    return np.asarray(tp, "datetime64[ns]") <= np.datetime64(f"{god - 1}-12-31", "ns")


def sdvig_priznakov(X: np.ndarray, tick, k: int = SDVIG_K2) -> np.ndarray:
    """Контроль к2: признаки строки i = признаки строки i − k в ряду той же бумаги (циклически); строки отсортированы по дате внутри бумаги."""
    tick, out = np.asarray(tick), np.empty_like(X)
    for t in np.unique(tick):
        ix = np.flatnonzero(tick == t)
        out[ix] = np.roll(X[ix], k, axis=0)
    return out


def fit_e1(X, y, alpha: float = ALPHA_E1):
    """E1: гамма-регрессия, лог-связь; стандартизация по строкам обучения с известными признаками; нет строк — None (множитель 1)."""
    ok = np.isfinite(X).all(axis=1)
    if not ok.any():
        return None
    mu, sd = X[ok].mean(axis=0), X[ok].std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    with np.errstate(all="ignore"):
        m = GammaRegressor(alpha=alpha, max_iter=5000, tol=1e-10).fit((X[ok] - mu) / sd, y[ok])
    return dict(mu=mu, sd=sd, m=m)


def predict_e1(mod, X) -> np.ndarray:
    """Множитель E1; строки с неизвестным признаком — 1."""
    out = np.ones(len(X))
    ok = np.isfinite(X).all(axis=1)
    if mod is not None and ok.any():
        with np.errstate(all="ignore"):
            out[ok] = mod["m"].predict((X[ok] - mod["mu"]) / mod["sd"])
    return out


def fit_e2(X, y) -> list:
    """E2: три бустинга с разными зёрнами (NaN признаков обрабатывает сама модель — подстановок нет)."""
    return [LGBMRegressor(**PARAMS_E2, random_state=s).fit(pd.DataFrame(X, columns=list(IMENA_X)), y) for s in ZERNA]


def predict_e2(mods, X) -> np.ndarray:
    """Множитель E2: среднее в логарифмах по зёрнам."""
    Xd = pd.DataFrame(X, columns=list(IMENA_X))
    return np.exp(np.mean([np.log(m.predict(Xd)) for m in mods], axis=0))


def vazhnost(god: int, e1, e2) -> list:
    """Важность признаков модели года: E1 — стандартизованный коэффициент (доля |β|), E2 — доля прироста (gain), среднее по зёрнам."""
    rows = []
    if e1 is not None:
        b = e1["m"].coef_
        for nm, v, dl in zip(IMENA_X, b, np.abs(b) / max(np.abs(b).sum(), 1e-300)):
            rows.append(dict(model="E1", god=god, priznak=nm, znachenie=float(v), dolya=float(dl)))
    g = np.mean([m.booster_.feature_importance("gain") / max(m.booster_.feature_importance("gain").sum(), 1e-300) for m in e2], axis=0)
    rows += [dict(model="E2", god=god, priznak=nm, znachenie=float(v), dolya=float(v)) for nm, v in zip(IMENA_X, g)]
    return rows


@dataclass
class Itog:
    d: pd.DataFrame
    F: dict  # имя → прогнозы на строках d: B, E1, E2, E_sr
    vazhnost: pd.DataFrame

    def panel(self) -> pd.DataFrame:
        d = self.d[["ticker", "date", "tp", "rv", "f_harj", "f_lgbm", "f_xgb"]].copy()
        d["f_A2"] = np.exp(np.log(d[[f"f_{c}" for c in KOMP]].to_numpy(float)).mean(axis=1))
        cols = {f"f_{k}": v for k, v in self.F.items()} | {f"m_{k}": self.F[k] / self.F["B"] for k in ("E1", "E2", "E_sr")}
        return pd.concat([d, pd.DataFrame(cols, index=d.index)], axis=1)


def schitat(df: pd.DataFrame, gody, sdvig: int = 0) -> Itog:
    """Б, E1, E2, E-ср на строках `df` (колонки `KOLONKI`); модель каждого года из `gody` — по строкам с tp ≤ 31.12.(год − 1); остальные годы — Б. sdvig > 0 — контроль к2."""
    d = df.reset_index(drop=True)
    B = osnova(d)
    X = priznaki(d, B)
    X = sdvig_priznakov(X, d["ticker"], sdvig) if sdvig else X
    rv = d["rv"].to_numpy(float)
    y, tp, god = rv / B, d["tp"].to_numpy("datetime64[ns]"), d["date"].dt.year.to_numpy()
    m1, m2, imp = np.ones(len(d)), np.ones(len(d)), []
    for Y in gody:
        tr = obuchenie(tp, Y) & np.isfinite(y) & (y > 0)
        te = god == Y
        if not tr.any() or not te.any():
            continue
        e1, e2 = fit_e1(X[tr], y[tr]), fit_e2(X[tr], y[tr])
        m1[te], m2[te] = predict_e1(e1, X[te]), predict_e2(e2, X[te])
        imp += vazhnost(Y, e1, e2)
    F = {"B": B, "E1": B * m1, "E2": B * m2, "E_sr": B * np.exp((np.log(m1) + np.log(m2)) / 3.0)}
    return Itog(d, F, pd.DataFrame(imp))


def utechka(df: pd.DataFrame, daty) -> float:
    """Подмена rv со строк tp > d и признаков и прогнозов компонент со строк date > d: макс. |Δ| прогнозов всех вариантов на строках date ≤ d (должно быть 0)."""
    out = 0.0
    for d in daty:
        d = np.datetime64(pd.Timestamp(d))
        gody = range(PERVYJ_GOD, pd.Timestamp(d).year + 1)
        d2 = df.copy()
        c = [*PRIZNAKI, "f_harj", "f_lgbm", "f_xgb"]
        d2[c] = d2[c].astype(float)
        d2.loc[d2["tp"].to_numpy("datetime64[ns]") > d, "rv"] *= 3.7
        pozzhe = d2["date"].to_numpy("datetime64[ns]") > d
        d2.loc[pozzhe, c] = d2.loc[pozzhe, c] * 3.7 + 0.5
        a, b = schitat(df, gody), schitat(d2, gody)
        ok = df["date"].to_numpy("datetime64[ns]") <= d
        out = max(out, max(float(np.abs(a.F[k][ok] - b.F[k][ok]).max()) for k in a.F))
    return out
