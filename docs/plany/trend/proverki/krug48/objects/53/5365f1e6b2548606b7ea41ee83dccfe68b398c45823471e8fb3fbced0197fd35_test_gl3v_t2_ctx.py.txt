"""T2-T: Ctx (`t2.ctx`): очистка по t⁺ (№ 15), окна блоков, цели X6a/X6b (М-11, М-12), ±inf→NaN (М-13), колонки (М-15),
граница 2022 (№ 17/36), ключ кэша (Д5). Панель синтетическая, файлы не читаются; мутанты — копии модуля в scratchpad."""
from __future__ import annotations

import functools

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import data
from tests.gl3v_t2_helpers import caught, end_of, make_ctx, mutant, raises, real, synth_panel

H = 22


@functools.lru_cache(maxsize=None)
def _P() -> pd.DataFrame:
    return synth_panel(0)


def _n_le(year: int) -> int:
    """Число торговых дат панели не позже 31.12.year (одинаково у всех бумаг)."""
    return int((_P()[_P()["ticker"] == "AAA"]["date"] <= pd.Timestamp(year, 12, 31)).sum())


def check_purge(C, mp) -> None:
    """Размеры обучения по t⁺: у бумаги число пар с t⁺ ≤ 31.12.Y−1 = (дат ≤ 31.12.Y−1) − h (оракул без ctx.tp)."""
    cx = make_ctx(mp, _P(), h=H, ctx_mod=C)
    valid = np.ones(cx.n, dtype=bool)
    for Y in range(2017, 2022):
        assert len(cx.full(Y, valid)) == 3 * (_n_le(Y - 1) - H), f"full({Y}): обучение не по t⁺ ≤ 31.12.{Y - 1}"
    for b in (2016, 2018, 2020):
        tr, va = cx.block(b, valid)
        assert len(tr) == 3 * (_n_le(b - 1) - H), f"block({b}): обучение блока не по t⁺"
        assert len(va) == 3 * (_n_le(b) - H - _n_le(b - 1)), f"block({b}): валидация блока заходит за t⁺ ≤ 31.12.{b}"
        assert not set(tr) & set(va), f"block({b}): обучение и валидация пересекаются (№ 99)"
        assert (cx.tp[tr] <= end_of(b - 1)).all() and (cx.tp[va] <= end_of(b)).all() and (cx.year[va] == b).all()


def check_blocks(C, mp) -> None:
    cx = make_ctx(mp, _P(), h=H, ctx_mod=C)
    assert [cx.blocks(Y) for Y in (2017, 2018, 2019, 2021)] == [[2016], [2016, 2017], [2016, 2017, 2018], [2018, 2019, 2020]]


PURGE_MUT = [
    ("full_by_date", ("idx = np.flatnonzero((self.tp <= np.datetime64(END(Y - 1))) & valid)",
                      "idx = np.flatnonzero((self.date <= np.datetime64(END(Y - 1))) & valid)"), check_purge),
    ("block_train_by_date", ("tr = np.flatnonzero((self.tp <= np.datetime64(END(b - 1))) & valid)",
                             "tr = np.flatnonzero((self.date <= np.datetime64(END(b - 1))) & valid)"), check_purge),
    ("block_val_not_closed", ("(self.year == b) & (self.tp <= np.datetime64(END(b))) & valid", "(self.year == b) & valid"), check_purge),
    ("blocks_with_year_Y", ("K = min(3, Y - 2016)", "K = min(3, Y - 2015)"), check_blocks),
]


def test_purge_honest(monkeypatch):
    check_purge(real("ctx"), monkeypatch)
    check_blocks(real("ctx"), monkeypatch)


@pytest.mark.parametrize("tag,repl,chk", PURGE_MUT, ids=[m[0] for m in PURGE_MUT])
def test_purge_mutants_caught(tag, repl, chk, monkeypatch):
    assert caught(chk, mutant("ctx", repl, tag="ctx_" + tag), monkeypatch), f"мутант {tag} не пойман"


def _perturb(P, tk, pos, f=7.0):
    q = P.copy()
    idx = q.index[q["ticker"] == tk][pos]
    q.loc[idx, "rv"] = q.loc[idx, "rv"] * f
    return data._add_targets(q), q.loc[idx, "date"]


def check_target_window(C, mp) -> None:
    """X6b (М-12): yc строки t зависит только от RV [t+1, t+h]; RV дня d* меняет yc ровно у строк d*−h … d*−1 (и y у строки d*−h)."""
    h, pos = 5, 1000
    P2, d_star = _perturb(_P(), "AAA", pos)
    c1, c2 = make_ctx(mp, _P(), h=h, ctx_mod=C), make_ctx(mp, P2, h=h, ctx_mod=C)
    dates = _P()[_P()["ticker"] == "AAA"]["date"].to_numpy()
    for name, a, b, lo, hi in (("yc", c1.yc, c2.yc, pos - h, pos - 1), ("y", c1.y, c2.y, pos - h, pos - h)):
        ch = np.flatnonzero(~np.isclose(a, b, rtol=1e-12, atol=0, equal_nan=True))
        sel = ch[c1.ticker[ch] == "AAA"]
        assert len(sel) == len(ch), f"{name}: изменились строки других бумаг"
        assert sorted(c1.date[sel]) == sorted(dates[lo:hi + 1]), f"{name}: окно цели X6b не [t+1, t+{h}]: изменены даты {sorted(c1.date[sel])[:3]}"


def check_rel_back(C, mp) -> None:
    cx = make_ctx(mp, _P(), h=5, ctx_mod=C)
    m0 = _P().set_index(["ticker", "date"])["rv_m0"].reindex(pd.MultiIndex.from_arrays([cx.ticker, cx.date])).to_numpy()
    t, valid = cx.target("rel")
    assert np.array_equal(valid, np.isfinite(m0)) and valid.sum() < cx.n, "rel: цель без rv_m0 обязана быть невалидной (не нулём)"
    assert np.allclose(t[valid], np.log(cx.y[valid] + 1e-10) - np.log(m0[valid]))
    idx = np.flatnonzero(valid)
    assert np.allclose(cx.back("rel", t[idx], idx), cx.y[idx], rtol=1e-9, atol=1e-9), "rel: прогноз без возврата rv_m0·exp(ŷ) (М-11)"
    assert np.allclose(cx.back("abs", np.log(cx.y[idx]), idx), cx.y[idx])
    ta, _ = cx.target("avg")
    assert np.allclose(ta, np.log(cx.yc + 1e-10))


TARGET_MUT = [
    ("yc_window_shifted", ('self.yc = pr[f"yc{h}"].to_numpy(dtype=float)',
                           'self.yc = pr.groupby("ticker")[f"yc{h}"].shift(-1).to_numpy(dtype=float)'), check_target_window),
    ("rel_without_m0", ('if kind == "rel":\n            f = self.m0[idx] * f', 'if kind == "relX":\n            f = self.m0[idx] * f'), check_rel_back),
    ("m0_shifted_plus1", ('self.m0 = pr["rv_m0"].to_numpy(dtype=float)', 'self.m0 = pr.groupby("ticker")["rv_m0"].shift(-1).to_numpy(dtype=float)'),
     check_rel_back),
]


def test_targets_honest(monkeypatch):
    check_target_window(real("ctx"), monkeypatch)
    check_rel_back(real("ctx"), monkeypatch)


@pytest.mark.parametrize("tag,repl,chk", TARGET_MUT, ids=[m[0] for m in TARGET_MUT])
def test_targets_mutants_caught(tag, repl, chk, monkeypatch):
    assert caught(chk, mutant("ctx", repl, tag="ctx_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_inf_nan(C, mp) -> None:
    """М-13: в X1a родные NaN сохранены, ±inf → NaN (не 0, Д4); в X0 NaN и ±inf → 0 (clean_features диссертации)."""
    P = _P().copy()
    rows = [10, 11, 12]
    P.loc[rows[0], "f1"], P.loc[rows[1], "f1"], P.loc[rows[2], "f1"] = np.inf, -np.inf, np.nan
    key = {(P.loc[r, "ticker"], P.loc[r, "date"]) for r in rows}
    for feat in ("mix", "x0"):
        cx = make_ctx(mp, P, h=5, feat=feat, ctx_mod=C)
        sel = np.array([(t, pd.Timestamp(d)) in key for t, d in zip(cx.ticker, cx.date)])
        col = cx.cols.index("f1")
        v = cx.X[sel, col]
        assert len(v) == 3 and cx.n_inf == 2, f"{feat}: ожидались 3 строки и 2 inf, получено {len(v)}, {cx.n_inf}"
        if feat == "mix":
            assert np.isnan(cx.X[:, col]).sum() == 3 and np.isnan(v).all(), "mix: ±inf/NaN не стали NaN (родные NaN потеряны)"
        else:
            assert not np.isnan(cx.X).any() and not np.isinf(cx.X).any() and (v == 0).all(), "x0: NaN/inf не заменены нулём"


INF_MUT = [
    ("inf_to_zero", ("self.X[np.isinf(self.X)] = np.nan", "self.X[np.isinf(self.X)] = 0.0")),
    ("mix_cleaned_like_x0", ('if feat == "x0":\n            self.X = core.clean', 'if True:\n            self.X = core.clean')),
    ("x0_not_cleaned", ("self.X = core.clean(X).astype(np.float32)", "self.X = X.astype(np.float32)")),
]


def test_inf_honest(monkeypatch):
    check_inf_nan(real("ctx"), monkeypatch)


@pytest.mark.parametrize("tag,repl", INF_MUT, ids=[m[0] for m in INF_MUT])
def test_inf_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_inf_nan, mutant("ctx", repl, tag="ctx_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_cols(C, mp) -> None:
    P = _P()
    cx = make_ctx(mp, P, h=5, extra=True, ctx_mod=C)
    assert cx.cols == list(("f0", "f1", "f2", "f3")) + ["rv_w0", "rv_m0"]
    v = P.set_index(["ticker", "date"])[["rv_w0", "rv_m0"]].reindex(pd.MultiIndex.from_arrays([cx.ticker, cx.date])).to_numpy()
    assert np.allclose(cx.X[:, -2:], v, equal_nan=True, rtol=1e-5), "X1d: добавленные колонки не rv_w0, rv_m0 панели"
    c8 = make_ctx(mp, P, h=5, cols8=True, ctx_mod=C)
    assert c8.cols == list(data.HARJ_D0) and len(c8.cols) == 8 and c8.X.shape[1] == 8, "K-v: ровно 8 входов (М-15)"


def test_cols_honest(monkeypatch):
    check_cols(real("ctx"), monkeypatch)


@pytest.mark.parametrize("tag,repl", [("extra_one_col", ('["rv_w0", "rv_m0"] if extra', '["rv_w0"] if extra')),
                                      ("cols8_one_swapped", ("list(data.HARJ_D0)", 'list(data.HARJ_D0)[:7] + ["f0"]'))])
def test_cols_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_cols, mutant("ctx", repl, tag="ctx_" + tag), monkeypatch), f"мутант {tag} не пойман"


def check_scope(C, mp) -> None:
    """В dev нет дат и t⁺ ≥ 2022: Ctx отказывает на панели с 2022 и на панели с t⁺ в 2022."""
    P22 = synth_panel(0, end="2022-03-31")
    assert raises(make_ctx, mp, P22, 5, "mix", False, False, C), "панель с датами 2022 принята в dev"
    Q = _P().copy()
    i = Q.index[(Q["ticker"] == "AAA") & Q["tp5"].notna()][-1]
    Q.loc[i, "tp5"] = pd.Timestamp("2022-01-05")
    assert raises(make_ctx, mp, Q, 5, "mix", False, False, C), "пара с t⁺ в 2022 принята в dev"
    make_ctx(mp, _P(), h=5, ctx_mod=C)


def test_scope_honest(monkeypatch):
    check_scope(real("ctx"), monkeypatch)


@pytest.mark.parametrize("tag,repl", [
    ("no_scope_assert", ('assert pr["date"].max() <= core.DEV_END and pr["tp"].max() <= core.DEV_END', "pass")),
    ("no_tp_clause", (' and pr["tp"].max() <= core.DEV_END', ""))])
def test_scope_mutants_caught(tag, repl, monkeypatch):
    assert caught(check_scope, mutant("ctx", repl, tag="ctx_" + tag), monkeypatch), f"мутант {tag} не пойман"


