"""HARJ-K5, решётка и движок на синтетике с известным ответом (карточка круга 5, разд. 2, 5): спецификация каждой клетки сверяется с таблицей КАРТОЧКИ (не с константами кода); окно k лет совпадает с расширяющимся
у якорей, где данных меньше k лет, и отличается у остальных; корень × окно 5–7 лет × непересекающиеся окна на модели с известными коэффициентами; PIT и дефектные пары клеток круга 5. Мутанты — копия модуля
с одной подложенной правкой (в памяти) — обязаны уронить проверку."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D
from models_v2.gl3v.harj_k4 import k4_spec as S4
from models_v2.gl3v.harj_k5 import k5_spec as S
from tests.test_gl3v_harj_k3_dvizhok import check_pit_counts, n_expected
from tests.test_gl3v_harj_k3_kit import killed, load_mutant, prep, raw_panel
from tests.test_gl3v_harj_k4_dvizhok import by_assert, check_known, exact_sqrt_panel

SPEC, DVIZH = "models_v2.gl3v.harj_k5.k5_spec", "models_v2.gl3v.harj_k3.k3_dvizhok"
CARD_ROW = re.compile(r"^\| (K5\.\S+(?:, K5\.\S+)*) \| (\d) \| (\d(?:, \d)*) лет \| (пересекающиеся|непересекающиеся) \|$")


def card_cells() -> list:
    """Клетки из таблицы раздела 2 карточки круга 5: (id, скачков, окно, непересекающиеся); строка таблицы — три id и три окна."""
    out = []
    for line in S.CARD.read_text(encoding="utf-8").splitlines():
        m = CARD_ROW.match(line)
        if m:
            out += [(i, int(m.group(2)), int(w), m.group(4) == "непересекающиеся") for i, w in zip(m.group(1).split(", "), m.group(3).split(", "))]
    return out


def check_grid(mod) -> None:
    card = card_cells()
    assert len(card) == 12, "в карточке 12 клеток"
    assert {(s.id, s.nj, s.window, s.nov) for s in mod.NEW} == set(card) and len(mod.NEW) == 12, "клетки ≠ таблице карточки"
    assert len({s.fields for s in mod.NEW}) == 12 and all(s.form == "sqrt" for s in mod.NEW), "12 различных клеток, форма — корень"
    assert len(mod.PAIRS) == 36 and {s.id for s, _ in mod.PAIRS} == {c[0] for c in card}
    assert len(mod.LATTICE) == 28 and len({s.fields for s in mod.LATTICE}) == 28 and len(mod.BY_ID) == 28, "корневая решётка кругов 3–5 — 28 различных клеток"
    assert {(s.nj, s.window, s.nov) for s in mod.LATTICE} == {(j, w, n) for j in (5, 1) for w in (None, 2, 3, 4, 5, 6, 7) for n in (False, True)}, "решётка неполная"


def test_grid_equals_card_table():
    check_grid(S)
    assert [c[0] for c in card_cells()][:3] == ["K5.k5-W5", "K5.k5-W6", "K5.k5-W7"]
    assert S.PRIOR == S4.GRID and [s.id for s in S.K3_OTHER] == [s.id for s in S4.K3_OTHER]


MUT_SPEC = [("окно 5 заменено на 6 в спецификации", 'nj=nj, nov=nov, window=window)', "nj=nj, nov=nov, window=(6 if window == 5 else window))"),
            ("окно 7 заменено на 6 в таблице окон", "WINDOWS = (5, 6, 7)", "WINDOWS = (5, 6, 6)"), ("клетка пропущена: окно 7", "WINDOWS = (5, 6, 7)", "WINDOWS = (5, 6)"),
            ("клетка пропущена: один скачок", "JUMPS = (5, 1)", "JUMPS = (5,)"), ("оси слиты: окна компонент", "nj=nj, nov=nov, window=window)", "nj=nj, nov=False, window=window)"),
            ("скачков 5 вместо 1", "nj=nj, nov=nov, window=window)", "nj=5, nov=nov, window=window)")]


@pytest.mark.parametrize("title,old,new", MUT_SPEC, ids=[m[0] for m in MUT_SPEC])
def test_grid_mutants(title, old, new):
    assert by_assert(check_grid, load_mutant(SPEC, old, new, "grid5"))


def test_build_cell_equals_prior_cells():
    for nj, w, nov in ((5, 4, False), (1, 4, True), (5, None, False)):
        assert S.build_cell(nj, w, nov).fields == S4.build_cell(nj, w, nov).fields
    assert S.build_cell(5, 4, False).id == "K5.k5-W4"


# ---- окно k лет против расширяющегося ----
@pytest.fixture(scope="module")
def noisy_full():
    return prep(raw_panel(seed=2, scale=True, spike=("SBER", "2018-05-14")), "full")


def first_year_cut(k: int) -> int:
    """Якоря a ≤ 2015 + k видят все данные (t_end − k лет = 31.12.(a−2−k) ≤ 31.12.2013 < 09.06.2014): окно k лет совпадает с расширяющимся."""
    return 2015 + k


def check_windows_vs_expanding(mod, p) -> None:
    ref_f, ref_i = mod.forecast(p, S.build_cell(5, None, False), 5, "full")
    for k in S.WINDOWS:
        fr, info = mod.forecast(p, S.build_cell(5, k, False), 5, "full")
        for a in S.FULL_YEARS:
            same = all(info[a][t]["n"] == ref_i[a][t]["n"] and np.allclose(info[a][t]["coef"], ref_i[a][t]["coef"], rtol=0, atol=1e-12) for t in S.TICKERS)
            assert same == (a <= first_year_cut(k)), f"окно {k} г., якорь {a}: совпадение с расширяющимся {same}, ожидалось {a <= first_year_cut(k)}"
        part = fr[fr["date"].dt.year <= first_year_cut(k)].set_index(["ticker", "date"])["f"]
        assert np.array_equal(part.to_numpy(), ref_f[ref_f["date"].dt.year <= first_year_cut(k)].set_index(["ticker", "date"])["f"].loc[part.index].to_numpy()), f"окно {k} г.: прогнозы до якоря {first_year_cut(k)} не совпали"


def test_window_equals_expanding_where_data_shorter_than_window(noisy_full):
    check_windows_vs_expanding(D, noisy_full)
    assert (2020, 2021) == (first_year_cut(5), first_year_cut(5) + 1)  # dev: у окна 5 лет отличается только якорь 2021; у окон 6 и 7 лет dev тождествен расширяющемуся
    assert first_year_cut(6) >= 2021 and first_year_cut(7) >= 2021


@pytest.mark.parametrize("title,old,new", [("окно захватывает лишний год", "pd.DateOffset(years=st.window)", "pd.DateOffset(years=st.window + 1)"),
                                           ("окно игнорируется", "    if st.window:\n        m &=", "    if False:\n        m &="),
                                           ("окно отсчитано от 31.12.(Y−1)", "train_end(a) - pd.DateOffset", "pd.Timestamp(a - 1, 12, 31) - pd.DateOffset")])
def test_window_mutants_killed(noisy_full, title, old, new):
    assert by_assert(check_windows_vs_expanding, load_mutant(DVIZH, old, new, "win5"), noisy_full)


# ---- известный ответ: корень × окно 5–7 лет × непересекающиеся ----
@pytest.fixture(scope="module")
def exact_nov_dev():
    return prep(exact_sqrt_panel(True), "dev")


def test_known_answer_root_window_5_7_nonoverlapping(exact_nov_dev):
    for k in (5, 7):
        check_known(D, exact_nov_dev, S.build_cell(5, k, True))


def test_known_answer_overlapping_cell_does_not_fit_nonoverlapping_truth(exact_nov_dev):
    assert by_assert(check_known, D, exact_nov_dev, S.build_cell(5, 6, False))


def test_known_answer_mutant_pooled_estimation(exact_nov_dev):
    m = load_mutant(DVIZH, "    i = tr[tk[tr] == t]\n    if len(i) < S.N_MIN:", "    i = tr\n    if len(i) < S.N_MIN:", "pool5")
    assert by_assert(check_known, m, exact_nov_dev, S.build_cell(5, 5, True))


# ---- PIT ----
@pytest.fixture(scope="module")
def noisy_dev():
    return prep(raw_panel(seed=2, scale=True, spike=("SBER", "2018-05-14")), "dev")


@pytest.mark.parametrize("nj,w,nov", [(5, 5, False), (5, 6, True), (1, 7, False), (1, 5, True)])
def test_pit_and_windows_of_k5_cells(noisy_dev, nj, w, nov):
    check_pit_counts(D, noisy_dev, S.build_cell(nj, w, nov), 5)


MUT_PIT = [("закрыто + 1", "return pd.Timestamp(a - 2, 12, 31)", "return pd.Timestamp(a - 1, 12, 31)"),
           ("окно захватывает лишний год", "pd.DateOffset(years=st.window)", "pd.DateOffset(years=st.window + 1)"),
           ("окно от 31.12.(Y−1)", "train_end(a) - pd.DateOffset", "pd.Timestamp(a - 1, 12, 31) - pd.DateOffset")]


@pytest.mark.parametrize("title,old,new", MUT_PIT, ids=[m[0] for m in MUT_PIT])
def test_pit_mutants_on_k5_cells(noisy_dev, title, old, new):
    mod = load_mutant(DVIZH, old, new, "k5pit")
    try:
        check_pit_counts(mod, noisy_dev, S.build_cell(5, 5, True), 5)
    except (AssertionError, mod.PitError):  # утверждение теста или собственная защита закрытости движка
        return
    raise AssertionError("мутант не пойман")


# ---- дефектные пары ----
@pytest.fixture(scope="module")
def defected():
    return prep(raw_panel(seed=3, defect=("IRAO", "2015-01-20")), "dev")


def check_defects(mod, p) -> None:
    days = mod.scan_days(p)
    for nj, w, nov, want in [(5, 5, True, 24), (5, 7, False, 24), (1, 6, True, 23), (1, 5, False, 23)]:
        st = S.build_cell(nj, w, nov)
        for h in S.HORIZONS:
            c = mod.excluded_counts(p, st, h, days)
            assert c["pairs"] == want and c["in_eval"] == 0, f"{st.id} h{h}: исключено {c['pairs']}, ожидалось {want}"
    st = S.build_cell(5, 5, True)
    fr, info = mod.forecast(p, st, 5, "dev")
    fl = mod.defect_flags(p, days, st, 5)
    for a in S.DEV_YEARS:
        assert info[a]["IRAO"]["n"] == n_expected(p, st, 5, a, "IRAO", fl), "в обучении остались дефектные пары"


def test_defect_pairs_of_k5_cells(defected):
    check_defects(D, defected)


def test_defect_mutant_pairs_in_training(defected):
    m = load_mutant(DVIZH, "    if excl:\n        base &= ~defect_flags(p, scan_days(p), st, h)", "    if False:\n        base &= ~defect_flags(p, scan_days(p), st, h)", "k5def")
    assert by_assert(check_defects, m, defected)
