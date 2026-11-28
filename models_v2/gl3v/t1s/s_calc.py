"""T1S: расчёт рядов лестницы упрощения HAR-J (карточка `T1/S/S_CARD.md`).

Цикл шагов повторяет `t1c2.c2_engine.base_forecast` для B0-подобных спецификаций (`diss`, расширяющееся окно, МНК sklearn, ln(y + 1e-10)),
но признаки — поднабор (ln RV_d, ln RV_w, ln RV_m): har3 / dm (день и месяц) / m (месяц). Чужие модули не правятся — только импорт.
Функции принимают панель (DataFrame), чтобы тесты работали на синтетике."""
from __future__ import annotations

import numpy as np
import pandas as pd

from models_v2.gl3v.common import data, wf
from models_v2.gl3v.kal import calc as kcalc, evalu, spec as kspec
from models_v2.gl3v.t1 import engine, feat, fit

from . import s_spec as S

_PANELS: dict = {}


def panel(scope: str) -> pd.DataFrame:
    if scope not in _PANELS:
        _PANELS[scope] = data.load(scope, "diss", fill="median")
    return _PANELS[scope]


def x_of(p: pd.DataFrame, kind: str) -> tuple:
    """Регрессоры ступени (ln RV окон, кончающихся днём t) и маска пригодных строк."""
    d, w, m = feat.rv_block(p, "d0")
    cols = {"har3": [d, w, m], "dm": [d, m], "m": [m]}[kind]
    raw = np.column_stack(cols)
    return feat.lg(raw), np.isfinite(raw).all(axis=1)


def base_forecast(p: pd.DataFrame, kind: str, het: str, h: int, scope: str) -> pd.DataFrame:
    """Прогнозы ln ŷ всех шагов (прогрев 2016 включён). Столбцы: date, ticker, step, tp, y, lnf, n_train."""
    cfg = engine.cfg_full({"timing": "d0", "jump": "none", "het": het})
    X, ok = x_of(p, kind)
    pr = data.pairs(p, h)
    tk = p["ticker"].to_numpy()
    rows = []
    for y in [2016] + list(wf.STEPS[scope]):
        st = wf.split(pr, y, 0, cfg["rule"], cfg["freq"], cfg["window"], 0)
        if not len(st.test):
            continue
        tr, _ = engine._train_idx(cfg, st, pr, None, y)
        tr = tr[ok[tr]]
        mod = fit.fit(X[tr], np.log(pr.loc[tr, "y"].to_numpy() + 1e-10), tk[tr], cfg["het"], None)
        te = st.test
        assert ok[te].all(), "в тесте есть строки с неполными окнами"
        rows.append(pd.DataFrame({"date": pr.loc[te, "date"].to_numpy(), "ticker": tk[te], "step": y, "tp": pr.loc[te, "tp"].to_numpy(),
                                  "y": pr.loc[te, "y"].to_numpy(), "lnf": fit.predict(mod, X[te], tk[te]), "n_train": len(tr)}))
    return pd.concat(rows, ignore_index=True)


def frame(fr: pd.DataFrame) -> pd.DataFrame:
    """Кадр оценки/калибровки (date, ticker, rv, f, tp); 2016 — прогрев, в метрики не входит."""
    d = fr[fr["date"].dt.year >= 2017]
    out = pd.DataFrame({"date": d["date"], "ticker": d["ticker"], "rv": d["y"], "f": np.clip(np.exp(d["lnf"].to_numpy()), 1e-10, None), "tp": d["tp"]})
    return out.reset_index(drop=True)


def cell(h: int) -> kspec.Cell:
    return kspec.Cell("HARS", "HAR-J, лист S", h, "s", False, S.ALL_VARS)


def calibrate(df: pd.DataFrame, h: int, kl: str) -> pd.DataFrame:
    """Ряд с множителем КЛ по закрытым парам (t⁺ ≤ d); КЛ0 — без изменений."""
    return df if kl == "KL0" else kcalc.calibrate(df, kl, cell(h))


def series_of(cand: str, h: int, scope: str) -> pd.DataFrame:
    kind, het = S.KINDS[cand]
    return frame(base_forecast(panel(scope), kind, het, h, scope))


def dev_rows(base: pd.DataFrame, alts: dict, h: int) -> tuple:
    """Строки правила (24) по вариантам КЛ на dev и выбранный вариант (`kal.evalu`: check, accepted, choose)."""
    rows = {}
    for v, a in alts.items():
        L = evalu.pair_L([base], [a])
        rows[v] = {"variant": v} | evalu.check(L, h, "dev")
    pick = evalu.choose({v: r for v, r in rows.items()})
    for v, r in rows.items():
        r["accepted"], r["selected"] = evalu.accepted(r), v == pick
    return list(rows.values()), pick
