"""T1-T: признаки К1/К6 (М-3, М-4, М-12, М-15, М-17 карточки C1_CARD разд. 6.2): известные ответы и мутанты."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.gl3v_t1_helpers import JB, caught, mutant, real, synth_panel

W5, W22 = 5, 22


def _panel(n_days: int = 90) -> pd.DataFrame:
    p = synth_panel(1, ("AAA", "BBB"), "2015-01-05", "2015-12-31").groupby("ticker").head(n_days).reset_index(drop=True)
    rng = np.random.default_rng(5)
    p["bv"] = p["rv"] * rng.uniform(0.5, 1.5, len(p))  # BV бывает больше RV (М-15)
    return p


def _expected_d0(p: pd.DataFrame, shift: int = 0) -> np.ndarray:
    """ln(RV_t), ln(среднее 5), ln(среднее 22) по окнам, оканчивающимся на t − shift (циклов вместо rolling)."""
    out = np.full((len(p), 3), np.nan)
    for t in p["ticker"].unique():
        ix = np.where(p["ticker"].to_numpy() == t)[0]
        s = p["rv"].to_numpy()[ix]
        for j in range(len(ix)):
            e = j - shift
            if e - (W22 - 1) < 0 or e >= len(ix):
                continue
            out[ix[j]] = np.log([s[e], s[e - W5 + 1:e + 1].mean(), s[e - W22 + 1:e + 1].mean()])
    return out


def check_d0_known(F) -> None:
    p = _panel()
    X, ok = F.build(p, {"timing": "d0", "jump": "none"})
    exp = _expected_d0(p)
    assert ok.sum() == np.isfinite(exp).all(axis=1).sum() > 100
    assert np.allclose(X[ok], exp[ok], atol=1e-12), "К1 (d0): окна должны оканчиваться днём t (длины 1, 5, 22)"
    assert not ok[:W22 - 1].any(), "первые 21 строк бумаги не имеют полного окна"


def check_d0_pit(F) -> None:
    """Будущее не меняет прошлое: подмена RV строк > j не меняет признаки строк ≤ j (К1, d0)."""
    p = _panel()
    j = 60
    q = p.copy()
    for t in p["ticker"].unique():
        ix = np.where(p["ticker"].to_numpy() == t)[0]
        q.loc[ix[j + 1:], "rv"] = q.loc[ix[j + 1:], "rv"] * 9.0
    a, ok = F.build(p, {"timing": "d0", "jump": "none"})
    b, _ = F.build(q, {"timing": "d0", "jump": "none"})
    rows = np.concatenate([np.where(p["ticker"].to_numpy() == t)[0][W22:j + 1] for t in p["ticker"].unique()])
    assert ok[rows].all()
    assert np.array_equal(a[rows], b[rows]), "признак строки t зависит от RV строк после t (утечка)"


def check_zero_substitution(F) -> None:
    """М-12: RV = 0 заменяется последним положительным; число подстановок = числу нулей."""
    p = _panel()
    ix = np.where(p["ticker"].to_numpy() == "AAA")[0]
    p.loc[ix[40], "rv"] = 0.0
    s, n = F.rv_pos(p)
    assert n == 1 and s.iloc[ix[40]] == p["rv"].iloc[ix[39]]
    X, ok = F.build(p, {"timing": "d0", "jump": "none"})
    assert abs(X[ix[40], 0] - np.log(p["rv"].iloc[ix[39]])) < 1e-12, "нулевой RV не заменён: ln(1e-10) = −23"


def check_k6d(F) -> None:
    """М-15: C + J = RV на каждой строке (включая BV > RV): exp(ln C) = RV·(1 − доля скачка) по тем же окнам."""
    p = _panel()
    X, ok = F.build(p, {"timing": "dm1", "jump": "k6d"})
    assert ok.sum() > 100 and (p["bv"] > p["rv"]).any()
    g = p["rv"].groupby(p["ticker"], sort=False)
    rv_win = [g.shift(1), g.transform(lambda x: x.rolling(5).mean()).groupby(p["ticker"], sort=False).shift(1),
              g.transform(lambda x: x.rolling(22).mean()).groupby(p["ticker"], sort=False).shift(1)]
    for k in range(3):
        lhs = np.exp(X[ok, k])
        rhs = rv_win[k].to_numpy()[ok] * (1 - X[ok, 3 + k])
        assert np.allclose(lhs, rhs, rtol=1e-9), f"C + J ≠ RV в окне {k} (C := BV?)"


def check_shift22(F) -> None:
    """М-17: блок скачков К0 сдвинут на 22 строки циклически ВНУТРИ бумаги (не по всей панели)."""
    p = _panel()
    base = F.jump_cols(p, "k0")
    sh = F.jump_cols(p, "shift22")
    for t in p["ticker"].unique():
        ix = np.where(p["ticker"].to_numpy() == t)[0]
        n = len(ix)
        assert np.array_equal(sh[ix[22:]], base[ix[:n - 22]]), "строка j ≠ исходная строка j−22 той же бумаги"
        assert np.array_equal(sh[ix[:22]], base[ix[n - 22:]]), "первые 22 строк не из хвоста той же бумаги"


def check_k6_blocks(F) -> None:
    p = _panel(60)
    assert F.jump_cols(p, "none").shape == (len(p), 0)
    k0, k6a = F.jump_cols(p, "k0"), F.jump_cols(p, "k6a")
    assert k0.shape == (len(p), 5) and np.array_equal(k6a, np.delete(k0, 1, axis=1)), "К6a = К0 без jump_annualized"
    q = p.head(4).copy()
    q[["jump", "jump_lag1", "jump_lag5", "jump_lag22"]] = np.array([[0.0, np.e, np.nan, 1.0]] * 4)
    b = F.jump_cols(q, "k6b")
    assert b.shape == (4, 8)
    assert np.allclose(b[0], [0, 1, 0, 1, 0, 1, 0, 0]), "k6b: индикатор I[J>0] и ln J·I (J=0 и NaN → 0)"


@pytest.mark.parametrize("name", ["known", "pit", "zero", "k6d", "shift22", "blocks"])
def test_honest_feat(name):
    F = real("feat")
    {"known": check_d0_known, "pit": check_d0_pit, "zero": check_zero_substitution, "k6d": check_k6d,
     "shift22": check_shift22, "blocks": check_k6_blocks}[name](F)


def test_lead_is_detected_by_pit_check():
    """Положительный контроль чувствительности: C-К1a (окна до t+1) — проверка PIT его блокирует."""
    F = real("feat")
    p = _panel()
    q = p.copy()
    ix = np.where(p["ticker"].to_numpy() == "AAA")[0]
    q.loc[ix[61:], "rv"] *= 9.0
    a, _ = F.build(p, {"timing": "lead", "jump": "none"})
    b, _ = F.build(q, {"timing": "lead", "jump": "none"})
    assert not np.array_equal(a[ix[60]], b[ix[60]]), "лидер должен видеть RV_{t+1}"


MUT = [
    ("d0_plus1", (('SHIFT = {"d0": 0,', 'SHIFT = {"d0": -1,'),), ("known", "pit")),            # № 1: К1 с днём t+1
    ("w5_to_4", (("x.rolling(5).mean()", "x.rolling(4).mean()"),), ("known",)),
    ("w5_to_6", (("x.rolling(5).mean()", "x.rolling(6).mean()"),), ("known",)),
    ("w22_to_21", (("x.rolling(22).mean()", "x.rolling(21).mean()"),), ("known",)),
    ("w22_to_23", (("x.rolling(22).mean()", "x.rolling(23).mean()"),), ("known",)),
    ("zero_not_replaced", (('s = p["rv"].where(~bad).groupby(p["ticker"], sort=False).ffill()', 's = p["rv"]'),), ("zero",)),
    ("c_equals_bv", (("cd, cw, cm = _win(p, rv - J, sh)", 'cd, cw, cm = _win(p, p["bv"], sh)'),), ("k6d",)),
    ("shift22_whole_panel", (('for ix in p.groupby("ticker", sort=False).indices.values():',
                              "for ix in [np.arange(len(p))]:"),), ("shift22",)),
    ("k6b_indicator_ge0", (("(J > 0).astype(float)", "(J >= 0).astype(float)"),), ("blocks",)),
]
CHECKS = {"known": check_d0_known, "pit": check_d0_pit, "zero": check_zero_substitution, "k6d": check_k6d,
          "shift22": check_shift22, "blocks": check_k6_blocks}


@pytest.mark.parametrize("tag,repl,names", MUT, ids=[m[0] for m in MUT])
def test_feat_mutants_caught(tag, repl, names):
    F = mutant("feat", *repl, tag=tag)
    for n in names:
        assert caught(CHECKS[n], F), f"мутант {tag} не пойман проверкой {n}"
