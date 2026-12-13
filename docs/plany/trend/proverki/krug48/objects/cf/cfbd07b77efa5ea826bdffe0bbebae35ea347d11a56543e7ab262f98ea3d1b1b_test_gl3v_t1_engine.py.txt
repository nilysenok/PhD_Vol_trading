"""T1-T: скользящий контроль engine.base_forecast на синтетической панели: граница обучения К0/К2, PIT (М-2, М-5, М-6, М-13),
окна и веса К4 (М-11), К1 без заглядывания (М-3). Реальные данные не читаются."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from tests.gl3v_t1_helpers import caught, mutant, perturb_targets, real, set_panel, synth_panel

H = 22
STEPS = [2016, 2017, 2018, 2019, 2020, 2021]
PANEL = synth_panel(7)


def _steps(fr: pd.DataFrame) -> dict:
    return {int(s): g for s, g in fr.groupby("step")}


def check_counts(E, cfg: dict, expected) -> None:
    """Число обучающих пар шага = независимый счёт по датам пар (expected(pr, y) → число)."""
    set_panel(E, PANEL)
    pr = data.pairs(PANEL, H)
    by = _steps(E.base_forecast(cfg, H))
    for y in STEPS:
        assert by[y]["n_train"].iloc[0] == expected(pr, y), f"шаг {y}: обучающих пар {by[y]['n_train'].iloc[0]} ≠ {expected(pr, y)}"


def exp_purged(pr, y):  # К2: t⁺ ≤ 31.12.(Y−1)
    return int((pr["tp"] <= pd.Timestamp(y - 1, 12, 31)).sum())


def exp_diss(pr, y):  # К0: год даты t < Y−1
    return int((pr["date"].dt.year < y - 1).sum())


def exp_window2(pr, y):  # К4-R2 (база К0): последние 2 года обучающих данных, конец T_end = 31.12.(Y−2)
    te = pd.Timestamp(y - 2, 12, 31)
    return int(((pr["date"].dt.year < y - 1) & (pr["date"] > te - pd.DateOffset(years=2))).sum())


def check_counts_purged(E):
    check_counts(E, {"rule": "purged"}, exp_purged)


def check_counts_diss(E):
    check_counts(E, {}, exp_diss)


def check_counts_window(E):
    check_counts(E, {"window": 2}, exp_window2)


def _same_before(a: pd.DataFrame, b: pd.DataFrame, last_step: int) -> None:
    a, b = a[a["step"] <= last_step], b[b["step"] <= last_step]
    assert len(a) == len(b) and np.array_equal(a["lnf"].to_numpy(), b["lnf"].to_numpy()), \
        f"прогнозы шагов ≤ {last_step} изменились от подмены целей из будущего (утечка)"


def check_pit(E, cfg: dict, rule: str, Y: int = 2019) -> None:
    """Подмена целей, не известных к шагу Y, не меняет прогнозы шагов ≤ Y; шага Y+1 — меняет (чувствительность)."""
    set_panel(E, PANEL)
    a = E.base_forecast(cfg, H)
    if rule == "purged":
        mask = PANEL[f"tp{H}"] > pd.Timestamp(Y - 1, 12, 31)
    else:
        mask = PANEL["date"].dt.year >= Y - 1
    set_panel(E, perturb_targets(PANEL, H, mask))
    b = E.base_forecast(cfg, H)
    _same_before(a, b, Y)
    assert not np.array_equal(a[a["step"] == Y + 1]["lnf"].to_numpy(), b[b["step"] == Y + 1]["lnf"].to_numpy()), \
        "подмена не повлияла на следующий шаг — тест нечувствителен"


def make_pit(cfg: dict, rule: str):
    def chk(E):
        check_pit(E, cfg, rule)
    chk.__name__ = f"pit_{rule}_{cfg.get('het', 'pool')}"
    return chk


PIT = [make_pit({"rule": "purged"}, "purged"), make_pit({"rule": "purged", "het": "fe"}, "purged"),
       make_pit({"rule": "purged", "het": "tick"}, "purged"), make_pit({"rule": "purged", "het": "eb"}, "purged"),
       make_pit({}, "diss"), make_pit({"het": "fe"}, "diss")]


class _Spy:
    """Подмена модуля fit в engine: запоминает веса, прогноз — настоящий."""
    def __init__(self):
        self.w = []
        self._f = real("fit")
        self.predict = self._f.predict

    def fit(self, X, y, tk, het, w=None, **kw):
        self.w.append(None if w is None else np.array(w))
        return self._f.fit(X, y, tk, het, w, **kw)


def check_weights(E) -> None:
    """К4-EW: вес = 2^(−возраст/hl), возраст в годах (дни/365,25) от T_end = 31.12.(Y−2); старые легче новых."""
    set_panel(E, PANEL)
    spy, old = _Spy(), E.fit
    E.fit = spy
    try:
        E.base_forecast({"hl": 2}, H)
    finally:
        E.fit = old
    pr = data.pairs(PANEL, H)
    for y, w in zip(STEPS, spy.w):
        tr = pr[pr["date"].dt.year < y - 1]
        exp = 2.0 ** (-(pd.Timestamp(y - 2, 12, 31) - tr["date"]).dt.days.to_numpy() / 365.25 / 2)
        assert np.allclose(w, exp, rtol=1e-12), f"шаг {y}: веса EW ≠ 2^(−возраст/hl)"
        assert w[np.argmax(tr["date"].to_numpy())] > w[np.argmin(tr["date"].to_numpy())], "старые тяжелее новых"


def check_k1_no_future(E) -> None:
    """М-3: К1 (окна до t): подмена RV после даты c не меняет прогнозы дат до c."""
    c = pd.Timestamp("2019-06-03")
    set_panel(E, PANEL)
    a = E.base_forecast({"timing": "d0", "rule": "purged"}, H)
    q = PANEL.copy()
    q.loc[q["date"] >= c, "rv"] *= 9.0
    set_panel(E, q)
    b = E.base_forecast({"timing": "d0", "rule": "purged"}, H)
    ma, mb = a[a["date"] < c], b[b["date"] < c]
    assert len(ma) == len(mb) > 100 and np.array_equal(ma["lnf"].to_numpy(), mb["lnf"].to_numpy()), "К1 использует RV после t"


HONEST = [check_counts_purged, check_counts_diss, check_counts_window, check_weights, check_k1_no_future] + PIT


@pytest.mark.parametrize("chk", HONEST, ids=[c.__name__ for c in HONEST])
def test_engine_honest(chk):
    chk(real("engine"))


TRAIN = "tr, t_end = _train_idx(cfg, st, pr, None, y)"
BY_T = TRAIN + '\n            tr = pr.index[pr["date"] < st.start].to_numpy()'
K0_Y1 = TRAIN + '\n            tr = pr.index[pr["date"].dt.year < y].to_numpy()'
K5_Y = TRAIN + '\n            tr = pr.index[pr["date"].dt.year <= y].to_numpy()'
by_name = {c.__name__: c for c in HONEST}
PURGED_PIT = [c for c in PIT if "purged" in c.__name__]
MUT = [
    ("purge_by_t_not_tplus", ((TRAIN, BY_T),), [check_counts_purged] + PURGED_PIT),               # М-5, М-6
    ("k0_year_Y_minus_1_in_training", ((TRAIN, K0_Y1),), [check_counts_diss, by_name["pit_diss_pool"]]),  # М-2
    ("k5_effects_with_year_Y", ((TRAIN, K5_Y),), [by_name["pit_purged_fe"], by_name["pit_purged_eb"],
                                                  by_name["pit_purged_tick"], by_name["pit_diss_fe"]]),  # М-13
    ("window_plus_one_year", (('None if cfg.get("stale") else cfg["window"]', 'None if cfg.get("stale") else cfg["window"] + 1'),),
     [check_counts_window]),                                                                             # М-11
    ("ew_weights_reversed", (('2.0 ** (-age / cfg["hl"])', '2.0 ** (age / cfg["hl"])'),), [check_weights]),
    ("ew_hl_in_days", (('.dt.days.to_numpy() / 365.25', '.dt.days.to_numpy()'),), [check_weights]),
]


@pytest.mark.parametrize("tag,repl,chks", MUT, ids=[m[0] for m in MUT])
def test_engine_mutants_caught(tag, repl, chks):
    E = mutant("engine", *repl, tag="eng_" + tag)
    for c in chks:
        assert caught(c, E), f"мутант {tag} не пойман {c.__name__}"


def test_k1_with_day_t_plus_1_caught_through_engine():
    """М-3 / № 1: К1 с окнами, оканчивающимися t+1 (SHIFT d0 = −1), ловится PIT-проверкой прогноза."""
    E = mutant("engine", tag="k1_lead_base")
    E.feat = mutant("feat", ('SHIFT = {"d0": 0,', 'SHIFT = {"d0": -1,'), tag="k1_lead")
    assert caught(check_k1_no_future, E)
    E.feat = real("feat")
    check_k1_no_future(E)


def test_k1_not_applied_caught():
    """К1 «не применён» (окна на t−1, как К0): известный ответ — признак d0 строки t равен ln RV_t, а не ln RV_{t−1}."""
    F = real("feat")
    p = PANEL[PANEL["ticker"] == "AAA"].head(60).reset_index(drop=True)
    X, ok = F.build(p, {"timing": "d0", "jump": "none"})
    assert np.allclose(X[ok, 0], np.log(p["rv"].to_numpy()[ok])) and not np.allclose(X[ok, 0], np.log(p["rv"].shift(1).to_numpy()[ok]))
    Xm, _ = F.build(p, {"timing": "dm1", "jump": "none"})
    assert np.allclose(Xm[:, 0], np.log(p["rv_d"].to_numpy()))


@pytest.fixture(autouse=True)
def _restore_real_engine_state():
    """Изоляция (класс № 43/52): синтетическая панель не остаётся в настоящем engine после теста."""
    E = real("engine")
    yield
    E._PANELS.clear()
    E._BASE.clear()
