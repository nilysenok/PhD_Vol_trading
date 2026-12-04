"""HARJ-K4, решётка и движок на синтетике с известным ответом (карточка круга 4, разд. 2, 5): полнота решётки 16 клеток против таблицы карточки; сочетание «корень × скользящее окно × непересекающиеся окна»
на модели с известными коэффициентами у каждой бумаги; PIT и окна для клеток круга 4; дефектные пары пятискачковых клеток. Мутанты — копия модуля с одной подложенной правкой (в памяти) — обязаны уронить проверку."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S3
from models_v2.gl3v.harj_k4 import k4_spec as S
from tests.test_gl3v_harj_k3_dvizhok import check_pit_counts, n_expected
from tests.test_gl3v_harj_k3_kit import killed, load_mutant, prep, raw_panel

SPEC, DVIZH = "models_v2.gl3v.harj_k4.k4_spec", "models_v2.gl3v.harj_k3.k3_dvizhok"
CARD_ROW = re.compile(r"^\| (K4\.\S+) \| (\d) \| (расширяющееся|(\d) (?:года|лет)) \| (пересекающиеся|непересекающиеся) \|$")


def card_cells() -> list:
    """Клетки из таблицы раздела 2 карточки круга 4: (id, скачков, окно или None, непересекающиеся)."""
    out = []
    for line in S.CARD.read_text(encoding="utf-8").splitlines():
        m = CARD_ROW.match(line)
        if m:
            out.append((m.group(1), int(m.group(2)), int(m.group(4)) if m.group(4) else None, m.group(5) == "непересекающиеся"))
    return out


# ---- полнота решётки ----
def check_grid(mod) -> None:
    card = card_cells()
    assert len(card) == 14, "в карточке 14 новых клеток"
    assert {(s.id, s.nj, s.window, s.nov) for s in mod.NEW} == set(card) and len(mod.NEW) == 14, "новые клетки ≠ таблице карточки"
    assert len(mod.GRID) == 16 and len({s.fields for s in mod.GRID}) == 16, "решётка 16 различных клеток"
    assert {(s.nj, s.window, s.nov) for s in mod.GRID} == {(j, w, n) for j in (5, 1) for w in (None, 2, 3, 4) for n in (False, True)}, "решётка неполная"
    assert all(s.form == "sqrt" for s in mod.GRID), "форма — корень"
    assert len(mod.PAIRS) == 42 and {s.id for s, _ in mod.PAIRS} == {c[0] for c in card}
    assert {s.id for s in mod.GRID if not s.id.startswith("K4.")} == {"K3.S3k", "K3.S3k1"}


def test_grid_is_full_and_equals_card():
    check_grid(S)
    assert [s.id for s in S.K3_OTHER] == [f"K3.{n}" for n in ("S1", "S2", "S3u", "S3u1", "S4-2", "S4-3", "S4-4", "S5", "L1", "L2", "L3")]


@pytest.mark.parametrize("old,new", [("WINDOWS = (None, 2, 3, 4)", "WINDOWS = (None, 2, 3)"), ("JUMPS = (5, 1)", "JUMPS = (5,)"),
                                     ('return St4(cell_name(nj, window, nov), what, form="sqrt", nj=nj, nov=nov, window=window)', 'return St4(cell_name(nj, window, nov), what, form="sqrt", nj=nj, nov=False, window=window)')],
                         ids=["клетка пропущена: окно 4", "клетка пропущена: один скачок", "оси слиты: окна компонент"])
def test_grid_mutants(old, new):
    assert killed(check_grid, load_mutant(SPEC, old, new, "grid"))


def test_build_cell_equals_k3_cells():
    for nj, n in ((5, "S3k"), (1, "S3k1")):
        assert S.build_cell(nj, None, False).fields == S3.BY_N[n].fields and S.build_cell(nj, None, False).id == f"K4.k{nj}"


# ---- известный ответ: корень × скользящее окно × непересекающиеся ----
def truth(k: int) -> tuple:
    return np.array([0.35, 0.25, 0.20]) + 0.02 * (k % 5) - 0.01 * (k % 3), np.array([0.010, 0.008, 0.012, 0.006, 0.009]) * (1 + 0.1 * (k % 4))


def exact_sqrt_panel(nov: bool = True, seed: int = 11) -> pd.DataFrame:
    """√RV_{t+1} = α_i + β_i·√(RV_t; mean RV_{t−4…t−1}; mean RV_{t−21…t−5}) + γ_i·√(5 J) — без шума; nov=False: окна пересекающиеся (t−4…t, t−21…t). Коэффициенты — свои у каждой бумаги."""
    raw = raw_panel(seed=seed)
    parts = []
    for k, (t, g) in enumerate(raw.groupby("ticker", sort=False)):
        g, (beta, gamma) = g.reset_index(drop=True).copy(), truth(k)
        rv, J = g["rv"].to_numpy().copy(), g[["jump", "jump_annualized", "jump_lag1", "jump_lag5", "jump_lag22"]].to_numpy()
        for i in range(22, len(g) - 1):
            x = [rv[i], rv[i - 4:i].mean() if nov else rv[i - 4:i + 1].mean(), rv[i - 21:i - 4].mean() if nov else rv[i - 21:i + 1].mean()]
            rv[i + 1] = (0.002 + 0.01 * k / 17 + beta @ np.sqrt(x) + gamma @ np.sqrt(np.nan_to_num(J[i]))) ** 2
        parts.append(g.assign(rv=rv))
    return pd.concat(parts, ignore_index=True)


@pytest.fixture(scope="module")
def exact_nov_dev():
    return prep(exact_sqrt_panel(True), "dev")


def check_known(mod, p, st=None) -> None:
    st = st or S.build_cell(5, 3, True)
    fr, info = mod.forecast(p, st, 1, "dev")
    for a in S.DEV_YEARS:
        for k, t in enumerate(S.TICKERS):
            beta, gamma = truth(k)
            c = np.array(info[a][t]["coef"])
            assert np.allclose(c[:3], beta, atol=1e-6) and np.allclose(c[3:8], gamma, atol=1e-6), f"{t} {a}: коэффициенты не равны истинным"
            assert abs(c[8] - (0.002 + 0.01 * k / 17)) < 1e-6, f"{t} {a}: константа"
    ok = ~fr["repl"].to_numpy()
    assert ok.mean() > 0.5 and np.allclose(fr["f"].to_numpy()[ok], fr["rv"].to_numpy()[ok], rtol=1e-6), "прогноз без шума обязан совпасть с фактом (вне замен фильтром)"


def test_known_answer_root_window_nonoverlapping(exact_nov_dev):
    check_known(D, exact_nov_dev)
    check_known(D, exact_nov_dev, S.build_cell(5, None, True))  # то же без скользящего окна
    assert len({tuple(np.round(truth(k)[0], 6)) for k in range(17)}) > 3


def by_assert(check, *args) -> bool:
    """Мутант убит по существу: проверка упала на утверждении (AssertionError), а не на постороннем исключении."""
    try:
        check(*args)
    except AssertionError:
        return True
    return False


def test_known_answer_overlapping_cell_does_not_fit_nonoverlapping_truth(exact_nov_dev):
    """Если ряд построен по непересекающимся окнам, клетка с пересекающимися его не восстанавливает (оси различимы)."""
    assert by_assert(check_known, D, exact_nov_dev, S.build_cell(5, 3, False))


MUT_ROOT = [("непересекающиеся окна в корне — как корень от пересекающихся", '    if not nov:\n        return np.column_stack(feat.rv_block(p, "d0"))', '    if True:\n        return np.column_stack(feat.rv_block(p, "d0"))'),
            ("недельное окно без сдвига", "rolling(4).mean().shift(1)", "rolling(4).mean()"), ("месячное окно t−4…t−21", "rolling(17).mean().shift(5)", "rolling(18).mean().shift(4)"),
            ("оценка по пулу вместо тикеров", "    i = tr[tk[tr] == t]\n    if len(i) < S.N_MIN:", "    i = tr\n    if len(i) < S.N_MIN:")]


@pytest.mark.parametrize("title,old,new", MUT_ROOT, ids=[m[0] for m in MUT_ROOT])
def test_known_answer_mutants(exact_nov_dev, title, old, new):
    assert by_assert(check_known, load_mutant(DVIZH, old, new, "k4known"), exact_nov_dev)


# ---- PIT и окна клеток круга 4 ----
@pytest.fixture(scope="module")
def noisy_dev():
    return prep(raw_panel(seed=2, scale=True, spike=("SBER", "2018-05-14")), "dev")


@pytest.mark.parametrize("nj,w,nov", [(5, 2, True), (5, 3, False), (1, 4, True), (5, None, True), (1, 2, False)])
def test_pit_and_windows_of_k4_cells(noisy_dev, nj, w, nov):
    check_pit_counts(D, noisy_dev, S.build_cell(nj, w, nov), 5)


MUT_PIT = [("закрыто + 1", "return pd.Timestamp(a - 2, 12, 31)", "return pd.Timestamp(a - 1, 12, 31)"),
           ("окно захватывает лишний год", "pd.DateOffset(years=st.window)", "pd.DateOffset(years=st.window + 1)"),
           ("окно от 31.12.(Y−1)", "train_end(a) - pd.DateOffset", "pd.Timestamp(a - 1, 12, 31) - pd.DateOffset")]


@pytest.mark.parametrize("title,old,new", MUT_PIT, ids=[m[0] for m in MUT_PIT])
def test_pit_mutants_on_k4_cells(noisy_dev, title, old, new):
    assert killed(check_pit_counts, load_mutant(DVIZH, old, new, "k4pit"), noisy_dev, S.build_cell(5, 3, True), 5)


# ---- дефектные пары: 24 у пятискачковых клеток, 23 у односкачковых ----
@pytest.fixture(scope="module")
def defected():
    return prep(raw_panel(seed=3, defect=("IRAO", "2015-01-20")), "dev")


def check_defects(mod, p) -> None:
    days = mod.scan_days(p)
    for nj, w, nov, want in [(5, 2, True, 24), (5, None, True, 24), (5, 4, False, 24), (1, 3, True, 23), (1, 2, False, 23)]:
        st = S.build_cell(nj, w, nov)
        for h in S.HORIZONS:
            c = mod.excluded_counts(p, st, h, days)
            assert c["pairs"] == want and c["in_eval"] == 0, f"{st.id} h{h}: исключено {c['pairs']}, ожидалось {want}"
    st = S.build_cell(5, None, True)
    fr, info = mod.forecast(p, st, 5, "dev")
    fl = mod.defect_flags(p, days, st, 5)
    for a in S.DEV_YEARS:
        assert info[a]["IRAO"]["n"] == n_expected(p, st, 5, a, "IRAO", fl), "в обучении остались дефектные пары"


def test_defect_pairs_of_k4_cells(defected):
    check_defects(D, defected)


def test_defect_mutant_pairs_in_training(defected):
    m = load_mutant(DVIZH, "    if excl:\n        base &= ~defect_flags(p, scan_days(p), st, h)", "    if False:\n        base &= ~defect_flags(p, scan_days(p), st, h)", "k4def")
    assert killed(check_defects, m, defected)


def test_defect_mutant_window_22(defected, monkeypatch):
    monkeypatch.setattr(S3.St, "win_rows", property(lambda self: 22))
    assert killed(check_defects, D, defected)
