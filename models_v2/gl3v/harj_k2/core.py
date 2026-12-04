"""HARJ-K2: ряды ступеней круга 2 — то же обучение, что в кругах 1 (`harj_h1.calc`, `harj_h5.engine`), но из ОБУЧЕНИЯ якоря исключены дефектные пары (`defect`).
Чужие пакеты не правятся: их формулы регрессоров, цели, фильтра, σ̂², КЛ1 и сборки кадра вызываются как есть; здесь только цикл якорей с обучающей выборкой без дефектных пар.
Исключаются ТОЛЬКО обучающие строки якоря: строки оценки (тест каждого года) и закрытость пар (`diss`: дата пары ≤ 31.12.(a − 2), цель t⁺ раньше 1 января года a) не меняются; σ̂² — по тем же парам обучения, уже без дефектных.
`excl = False` — контроль: код воспроизводит ряды круга 1 (до 1e-9)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.harj_h1 import calc as K1
from models_v2.gl3v.harj_h5 import engine as E5, ladder as L5
from models_v2.gl3v.t1 import engine, fit
from models_v2.gl3v.t1s import s_calc as C1
from models_v2.gl3v.t1s5 import calc as C5

from . import defect, spec as S

_CACHE: dict = {}
NO_BAD = pd.MultiIndex.from_arrays([[], []], names=["ticker", "date"])


class PitError(Exception):
    """Обучающая пара якоря не закрыта к его началу (дата позже 31.12.(a − 2) или цель t⁺ не раньше 1 января года a)."""


def panel(h: int, scope: str) -> pd.DataFrame:
    """Панель семейства горизонта: h = 1 — `t1.engine.panel`, h = 5 — панель лестницы h5 (до 31.12.2025, индекс 0..n−1)."""
    if (h, scope) not in _CACHE:
        _CACHE[(h, scope)] = engine.panel(scope) if h == 1 else L5.Ladder().panel(scope)
    return _CACHE[(h, scope)]


def scan_days() -> pd.DataFrame:
    """Скан панели full до 31.12.2025 правилом карточки (до обучения)."""
    return defect.scan(panel(1, "full"), S.LAST_DATE)


def bad_keys(h: int) -> pd.MultiIndex:
    return defect.bad_pairs(panel(1, "full"), scan_days(), h, S.LAST_DATE)


def drop_bad(pr: pd.DataFrame, idx: np.ndarray, bad: pd.MultiIndex) -> np.ndarray:
    """Строки `idx` пар `pr` без дефектных пар (ключ — бумага и дата строки t)."""
    if not len(idx) or not len(bad):
        return idx
    keys = pd.MultiIndex.from_arrays([pr.loc[idx, "ticker"].to_numpy(), pr.loc[idx, "date"].to_numpy()])
    return idx[~keys.isin(bad)]


def _train(pr: pd.DataFrame, cfg: dict, a: int) -> np.ndarray:
    """Обучающие строки якоря a — правило `diss` проекта: пары с датой ≤ 31.12.(a − 2)."""
    return engine._train_idx(cfg, wf.split(pr, a, 0, cfg["rule"], cfg["freq"], cfg["window"], 0), pr, None, a)[0]


def _test(pr: pd.DataFrame, y: int, cfg: dict) -> np.ndarray:
    return wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0).test


def design(p: pd.DataFrame, st: S.St) -> tuple:
    """(X, ok): регрессоры ступени и маска полных окон — функциями семейства горизонта."""
    return K1.x_form(p, st.form) if st.h == 1 else E5.design(p, st.form, st.rv)


def fit_anchor(X, ok, pr, tk, cfg, a: int, st: S.St, bad: pd.MultiIndex, excl: bool) -> dict:
    """Модель якоря a: МНК по обучающим парам без дефектных; σ̂² = Σû²/(n − p) по ТЕМ ЖЕ парам; границы и среднее цели обучения — для фильтра 1а/1б."""
    tr0 = _train(pr, cfg, a)
    tr0 = tr0[ok[tr0]]
    fit_rows = drop_bad(pr, tr0, bad) if excl else tr0
    s2_rows = fit_rows
    if len(fit_rows) and (pr.loc[fit_rows, "tp"].max() >= pd.Timestamp(a, 1, 1) or pr.loc[fit_rows, "date"].max() > pd.Timestamp(a - 2, 12, 31)):
        raise PitError(f"якорь {a}: в обучении пара с датой/целью позже границы 31.12.{a - 2} / 1 января {a}")
    yt = K1.y_form(pr.loc[fit_rows, "y"].to_numpy(), st.form)
    mod = fit.fit(X[fit_rows], yt, tk[fit_rows], st.svob, None)
    ys = K1.y_form(pr.loc[s2_rows, "y"].to_numpy(), st.form)
    n_par = X.shape[1] + (len(np.unique(tk[s2_rows])) if st.svob == "fe" else 1)
    s2 = C5.resid_var(ys - fit.predict(mod, X[s2_rows], tk[s2_rows]), n_par)
    return {"mod": mod, "n_train": int(len(fit_rows)), "n_excl": int(len(tr0) - len(fit_rows)), "s2": s2, "lo": float(yt.min()), "hi": float(yt.max()), "mean": float(yt.mean()),
            "coef": np.append(mod["pool"][0], mod["pool"][1])}


def forecast_rows(p: pd.DataFrame, st: S.St, scope: str, bad: pd.MultiIndex, excl: bool) -> tuple:
    """Прогнозы шагов ≤ 2025 (кадр: date, ticker, step, tp, y, z, n_train, s2, repl) и сведения якорей. Фильтр 1а/1б — по границам цели обучения СВОЕГО якоря (уже без дефектных пар)."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": st.svob})
    X, ok = design(p, st)
    pr, tk, cache, rows = data.pairs(p, st.h), p["ticker"].to_numpy(), {}, []
    for y in [y for y in wf.STEPS[scope] if y <= int(S.LAST_DATE[:4])]:
        te = _test(pr, y, cfg)
        if not len(te):
            continue
        a = C5.anchor(y, st.k)
        if a not in cache:
            cache[a] = fit_anchor(X, ok, pr, tk, cfg, a, st, bad, excl)
        m = cache[a]
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        z, repl = fit.predict(m["mod"], X[te], tk[te]), np.zeros(len(te), bool)
        if st.form != "ln":
            z, repl = K1.filter_levels(z, m["lo"], m["hi"], m["mean"])
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(), "y": pr.loc[te, "y"].to_numpy(),
                                  "z": z, "n_train": m["n_train"], "s2": m["s2"], "repl": repl}))
    return pd.concat(rows, ignore_index=True), {a: {k: v for k, v in m.items() if k != "mod"} for a, m in cache.items()}


def _frame_h1(r: pd.DataFrame, st: S.St, scope: str) -> pd.DataFrame:
    fr = pd.DataFrame({"date": r["date"], "ticker": r["ticker"], "rv": r["y"], "f": K1.to_f(r["z"].to_numpy(), st.form, r["s2"].to_numpy(), st.kal), "tp": r["tp"], "repl": r["repl"], "step": r["step"]})
    if st.kal == "KL1":
        flag = fr[["repl", "step"]].reset_index(drop=True)
        fr = K1.apply_kl1(fr).reset_index(drop=True).join(flag)
    K1.check_window(fr, scope)
    return fr


def _frame_h5(r: pd.DataFrame, st: S.St) -> pd.DataFrame:
    fr = E5.frame(r, st.form, st.sig)
    return E5.guard_dates(C1.calibrate(fr, 5, "KL1") if st.kal == "KL1" else fr)


def excluded_counts(h: int) -> list:
    """Для каждого якоря 2017…2025 горизонта h: обучающих пар (с полными окнами) и сколько из них дефектных; и сколько дефектных пар среди строк оценки 2017–2025 (обязано быть 0 у IRAO 2015)."""
    p = panel(h, "full")
    cfg, bad = engine.cfg_full({"timing": "d0", "jump": "none", "het": "pool"}), bad_keys(h)
    X, ok = K1.x_form(p, "ln")
    pr, out = data.pairs(p, h), []
    for a in sorted({C5.anchor(y, k) for y in S.FULL_YEARS for k in (1, 2)}):
        tr = _train(pr, cfg, a)
        tr = tr[ok[tr]]
        out.append({"h": h, "anchor": a, "train_pairs": int(len(tr)), "excluded": int(len(tr) - len(drop_bad(pr, tr, bad)))})
    te = np.concatenate([_test(pr, y, cfg) for y in S.FULL_YEARS])
    out.append({"h": h, "anchor": "eval", "train_pairs": int(len(te)), "excluded": int(len(te) - len(drop_bad(pr, te, bad)))})
    return out


def series(st: S.St, scope: str, excl: bool = True) -> tuple:
    """Итоговый кадр ступени (с КЛ1, если kal = KL1) и сведения якорей. excl = False — контроль воспроизведения круга 1."""
    p = panel(st.h, scope)
    r, info = forecast_rows(p, st, scope, bad_keys(st.h) if excl else NO_BAD, excl)
    return (_frame_h1(r, st, scope) if st.h == 1 else _frame_h5(r, st)), info
