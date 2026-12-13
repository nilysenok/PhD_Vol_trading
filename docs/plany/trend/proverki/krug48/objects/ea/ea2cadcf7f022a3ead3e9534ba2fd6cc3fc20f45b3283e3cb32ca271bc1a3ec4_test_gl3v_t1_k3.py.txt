"""T1-T: поправка К3 (apply_k3): известные ответы F, PIT пула «закрыто + 1», мутанты М-1, М-7, М-8, М-9."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_helpers import loss_frame  # noqa: F401  (проверка, что общий помощник L0 доступен)
from tests.gl3v_t1_helpers import caught, k3_frame, mutant, real

E3 = [0.0, 1.0, 2.0]  # выборочная дисперсия ddof=1 равна 1, ddof=0 — 2/3
TEST_ROW = ("2018-02-01", "A", 0.0)


def _tiny(extra: list | None = None) -> pd.DataFrame:
    rows = [("2017-03-01", "A", E3[0]), ("2017-04-03", "A", E3[1]), ("2017-05-02", "A", E3[2])]
    return k3_frame(rows + (extra or []) + [TEST_ROW])


def _f2018(E, var, fr) -> float:
    out = E.apply_k3(fr, var)
    return float(out[out["date"] == pd.Timestamp("2018-02-01")]["F"].iloc[0])


def check_known(E) -> None:
    """Известные ответы F на пуле e = (0, 1, 2): c — exp(s²/2) с ddof=1 (s²=1); f — среднее exp(e); a — то же, что c."""
    fr = _tiny()
    assert _f2018(E, "c", fr) == pytest.approx(np.exp(0.5), rel=1e-8), "κ = 0,5 и ddof = 1"
    assert _f2018(E, "a", fr) == pytest.approx(np.exp(0.5), rel=1e-8)
    assert _f2018(E, "f", fr) == pytest.approx(np.mean(np.exp(E3)), rel=1e-8), "Duan: среднее экспонент остатков"
    assert _f2018(E, None, fr) == 1.0 and _f2018(E, "c125", fr) == 1.25


def check_known_robust(E) -> None:
    """MAD с 1,4826: пул (0,1,2,3,10): медиана 2, MAD 1 → s = 1,4826."""
    rows = [(f"2017-0{k + 1}-03", "A", e) for k, e in enumerate([0.0, 1.0, 2.0, 3.0, 10.0])]
    fr = k3_frame(rows + [TEST_ROW])
    assert _f2018(E, "d", fr) == pytest.approx(np.exp(0.5 * 1.4826 ** 2), rel=1e-8)


def check_pit(E) -> None:
    """М-7: в пул года Y не входят пары с t⁺ > 31.12.(Y−1) и пары года Y; будущее не меняет F года Y."""
    base = _f2018(E, "c", _tiny())
    boundary = [("2017-12-29", "A", 5.0)]  # t⁺ = 2017-12-30 допустим; нужна пара с t⁺ в 2018:
    fr = _tiny(boundary)
    fr.loc[fr["date"] == pd.Timestamp("2017-12-29"), "tp"] = pd.Timestamp("2018-01-02")
    assert _f2018(E, "c", fr) == pytest.approx(base, rel=1e-8), "пара с t⁺ = 02.01.2018 попала в пул 2018 (нет «закрыто + 1»)"
    fut = _tiny([("2018-06-01", "A", 9.0), ("2019-01-10", "A", 9.0)])
    assert _f2018(E, "c", fut) == pytest.approx(base, rel=1e-8), "пул года Y содержит данные года Y или позже"
    # положительный контроль чувствительности: допустимая пара (t⁺ ≤ 31.12.2017) пул меняет
    ok_pair = _tiny([("2017-12-20", "A", 5.0)])
    assert _f2018(E, "c", ok_pair) != pytest.approx(base, rel=1e-6)


def check_year_pools(E) -> None:
    """a, b — пул только года Y−1; c, d, e, f — 3 года (Y−3…Y−1)."""
    rows = [("2016-03-01", "A", 5.0), ("2016-04-01", "A", -5.0), ("2016-05-02", "A", 3.0)]
    fr = _tiny(rows)
    assert _f2018(E, "a", fr) == pytest.approx(np.exp(0.5), rel=1e-8), "a: только 2017"
    assert _f2018(E, "c", fr) == pytest.approx(np.exp(0.5 * np.var(E3 + [5.0, -5.0, 3.0], ddof=1)), rel=1e-5)  # ln(y + 1e-10) в движке


def check_per_ticker(E) -> None:
    """К3e: s²_i по бумаге при ≥ 60 остатков, иначе s² пула."""
    rA = [(f"2017-{1 + k // 28:02d}-{1 + k % 28:02d}", "A", 1.0 if k % 2 else -1.0) for k in range(60)]
    rB = [(f"2017-{7 + k // 28:02d}-{1 + k % 28:02d}", "B", 3.0 if k % 2 else -3.0) for k in range(20)]
    fr = k3_frame(rA + rB + [TEST_ROW, ("2018-02-01", "B", 0.0)])
    out = E.apply_k3(fr, "e")
    e_all = np.array([r[2] for r in rA + rB])
    fa = out[(out["date"] == "2018-02-01") & (out["ticker"] == "A")]["F"].iloc[0]
    fb = out[(out["date"] == "2018-02-01") & (out["ticker"] == "B")]["F"].iloc[0]
    assert fa == pytest.approx(np.exp(0.5 * np.var([r[2] for r in rA], ddof=1)), rel=1e-8), "А: своя s² (60 остатков)"
    assert fb == pytest.approx(np.exp(0.5 * np.var(e_all, ddof=1)), rel=1e-8), "В: 20 остатков < 60 — s² пула"


def check_lognormal(E) -> None:
    """Логнормальная синтетика σ = 0,8: F ≈ exp(σ²/2) для c, d (робастная), f; прогноз f = exp(ln ŷ)·F (М-1)."""
    rng = np.random.default_rng(3)
    e = rng.normal(0, 0.8, 4000)
    d = pd.bdate_range("2014-01-01", periods=4000)
    rows = [(str(d[i].date()), "A", e[i]) for i in range(4000) if d[i] < pd.Timestamp("2017-12-31")]
    fr = k3_frame(rows + [TEST_ROW])
    for v in ("c", "d", "f"):
        assert _f2018(E, v, fr) == pytest.approx(np.exp(0.32), rel=0.03), f"К3{v}: F ≠ exp(s²/2)"
    out = E.apply_k3(k3_frame([("2017-03-01", "A", 0.0), ("2018-02-01", "A", 0.0)]).assign(lnf=np.log(2.0)), None)
    assert np.allclose(out["f"], 2.0), "М-1: f = exp(ln ŷ) (без exp прогноз в лог-масштабе)"


def check_duan_grid(E) -> None:
    """М-9: F К3f = среднее exp(остатков) минимизирует QLIKE пула (сетка по F); логарифм среднего — не минимум."""
    from models_v2.gl3v.common import evalq
    rng = np.random.default_rng(8)
    e = rng.normal(0, 0.7, 600)
    fr = k3_frame([(f"2017-{1 + i // 50:02d}-{1 + i % 28:02d}", "A", e[i]) for i in range(600)] + [TEST_ROW])
    F = _f2018(E, "f", fr)
    y = np.exp(e)
    q = lambda g: float(np.mean(evalq.qlike(y, np.full(600, g))))
    grid = F * np.linspace(0.8, 1.25, 91)
    assert q(F) <= min(q(g) for g in grid) + 1e-12, "F не минимизирует QLIKE на пуле остатков"


CHECKS = [check_known, check_known_robust, check_pit, check_year_pools, check_per_ticker, check_lognormal, check_duan_grid]


@pytest.mark.parametrize("chk", CHECKS, ids=[c.__name__ for c in CHECKS])
def test_k3_honest(chk):
    chk(real("engine"))


MUT = [  # (тег, подмены, проверки, обязаны поймать)
    ("kappa_1", (("F[row] = np.exp(0.5 * s_all)", "F[row] = np.exp(1.0 * s_all)"),), (check_known,)),
    ("ddof0", (("np.var(e, ddof=1)", "np.var(e, ddof=0)"),), (check_known,)),
    ("mad_without_1_4826", (("(1.4826 * np.median", "(np.median"),), (check_known_robust,)),
    ("duan_log_of_mean", (("float(np.mean(np.exp(ep)))", "float(np.exp(np.mean(ep)))"),), (check_known, check_duan_grid)),
    ("no_closed_plus_one", (("& (tp <= pd.Timestamp(Y - 1, 12, 31)).to_numpy()", ""),), (check_pit,)),
    ("pool_with_year_Y_no_tp", (("(yr <= Y - 1) & (tp <= pd.Timestamp(Y - 1, 12, 31)).to_numpy()", "(yr <= Y)"),), (check_pit,)),
    ("a_not_year_Y_minus_1", (('if var in ("a", "b"):', 'if var in ("b",):'),), (check_year_pools,)),
    ("e_threshold_6", (("len(et) >= 60", "len(et) >= 6"),), (check_per_ticker,)),
    ("no_exp_in_forecast", (('np.clip(np.exp(fr["lnf"].to_numpy()) * F', 'np.clip(fr["lnf"].to_numpy() * F'),), (check_lognormal,)),
]


@pytest.mark.parametrize("tag,repl,chks", MUT, ids=[m[0] for m in MUT])
def test_k3_mutants_caught(tag, repl, chks):
    E = mutant("engine", *repl, tag="k3_" + tag)
    for c in chks:
        assert caught(c, E), f"мутант {tag} не пойман {c.__name__}"
