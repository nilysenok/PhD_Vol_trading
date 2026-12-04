"""Лист H22, замечание проверяющего 2 (M1, M2): известный ответ бутстрапа по датам `h22_boot.dates` — ловит «пул вместо среднего по бумагам» и «длина блока игнорируется».

(1) Оракул по явным индексам: те же индексы `boot.stationary_indices`, М17* каждой выборки считается циклами по бумагам; панель с РАЗНЫМ числом строк у бумаг,
    поэтому пул (сумма потерь / сумма наблюдений по всем бумагам) отличается от среднего по бумагам.
(2) Точная вероятность: у одной даты огромная потеря, М17* ≥ цели ⇔ дата вошла в выборку. P(дата вошла) для блока 1 — 1 − (1 − 1/T)^T; для среднего блока b — точная
    динамика по состояниям (позиция в блоке с вероятностью 1/b начинается заново), она зависит от b: блок игнорируется ⇒ доля другая.
Мутант — копия модуля во временном каталоге теста; замена обязана найтись (`mutant` из `test_gl3v_xgbfix_h22_mut`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import boot
from models_v2.gl3v.xgbfix import h22_boot as B
from tests.test_gl3v_xgbfix_h22_mut import mutant

TICK = [f"T{k:02d}" for k in range(17)]
T_DATES, HUGE_AT = 40, 17


def unequal_panel(n_dates: int = 30) -> pd.DataFrame:
    """17 бумаг × даты; бумага k пропускает дату t при (3k + 5t) % 7 == 0 — число строк разное у бумаг; потеря зависит от бумаги и даты."""
    d = pd.bdate_range("2017-01-02", periods=n_dates)
    rows = [(x, TICK[k], 1.0 + ((7 * k + 11 * t) % 13) / 4.0) for t, x in enumerate(d) for k in range(17) if (3 * k + 5 * t) % 7 != 0]
    L = pd.DataFrame(rows, columns=["date", "ticker", "a"])
    L["rv"], L["year"] = 1.0, 2017
    assert L.groupby("ticker").size().nunique() > 1
    return L


def huge_panel(n_dates: int = T_DATES, j: int = HUGE_AT, huge: float = 4000.0) -> pd.DataFrame:
    """Все бумаги и даты на месте, потеря 1, в дате номер j — `huge` у всех бумаг: М17* = (k·huge + (T − k)) / T, k — число вхождений даты j."""
    d = pd.bdate_range("2017-01-02", periods=n_dates)
    L = pd.DataFrame([(x, t) for x in d for t in TICK], columns=["date", "ticker"])
    L["a"] = np.where(L["date"] == d[j], huge, 1.0)
    L["rv"], L["year"] = 1.0, 2017
    return L


def oracle(L: pd.DataFrame, block: int, n: int, seed: int) -> np.ndarray:
    """М17* выборок по явным индексам (одна пачка: n ≤ 500, тот же генератор): для каждой бумаги — среднее потерь по выбранным датам с кратностью, затем среднее по бумагам."""
    dts = np.sort(L["date"].unique())
    idx = boot.stationary_indices(len(dts), block, n, np.random.default_rng(seed))
    pos = {pd.Timestamp(x): i for i, x in enumerate(dts)}
    val = {t: {pos[x]: a for x, a in zip(g["date"], g["a"])} for t, g in L.groupby("ticker")}
    return np.array([np.mean([np.mean([val[t][i] for i in row if i in val[t]]) for t in TICK]) for row in idx])


def p_absent(T: int, block: int, j: int) -> float:
    """Точная вероятность, что дата j не вошла ни в одну из T позиций стационарной выборки: f[i] — масса «ещё не было j, сейчас индекс i»;
    позиция 0 — равномерный старт; дальше с вероятностью 1/block — новый равномерный старт, иначе следующий индекс по кругу."""
    f = np.full(T, 1.0 / T)
    f[j] = 0.0
    for _ in range(T - 1):
        g = np.roll(f, 1) * (1.0 - 1.0 / block) + f.sum() / (block * T)
        g[j] = 0.0
        f = g
    return float(f.sum())


def share_present(mod, block: int, n: int = 20000, seed: int = 5) -> float:
    """Доля выборок с М17* ≥ 50 при огромной потере в одной дате: вхождение даты в выборку."""
    return mod.share_ge(mod.dates(huge_panel(), block, n, seed=seed), 50.0)


def assert_boot_oracle(mod) -> None:
    """Известный ответ 1: М17* каждой выборки = среднее по бумагам от среднего потерь бумаги (не пул)."""
    L = unequal_panel()
    for block in (1, 5):
        assert np.allclose(mod.dates(L, block, 300, seed=7), oracle(L, block, 300, 7), rtol=0, atol=1e-12), block


def assert_boot_block(mod) -> None:
    """Известный ответ 2: доля выборок, где дата с огромной потерей встретилась, равна точной вероятности для данной длины блока (допуск 0,012 ≈ 3,4σ при B = 20 000)."""
    assert abs(p_absent(T_DATES, 1, HUGE_AT) - (1 - 1 / T_DATES) ** T_DATES) < 1e-12  # блок 1 — классическая формула
    for block in (1, 10):
        exp = 1.0 - p_absent(T_DATES, block, HUGE_AT)
        assert abs(share_present(mod, block) - exp) < 0.012, (block, exp)


def assert_count_known(mod) -> None:
    """Известный ответ 3: `dates_with_count` — тот же М17*, что `dates`, и k — число вхождений именно даты `day`: М17* ≥ цели ⇔ k ≥ 1."""
    L = huge_panel()
    day = pd.bdate_range("2017-01-02", periods=T_DATES)[HUGE_AT]
    x, k = mod.dates_with_count(L, day, 10, 700, seed=3)
    assert x.tobytes() == mod.dates(L, 10, 700, seed=3).tobytes() and len(k) == 700
    assert np.array_equal(x >= 50.0, k >= 1)
    assert np.allclose(x, (k * 4000.0 + (T_DATES - k)) / T_DATES, rtol=0, atol=1e-9)  # само число вхождений совпадает с М17*


def test_original_passes_all_known_answers() -> None:
    assert_boot_oracle(B)
    assert_boot_block(B)
    assert_count_known(B)


def test_block_test_has_power() -> None:
    """Тест длины блока различает блок 10 и блок 1 с запасом (иначе мутант «блок игнорируется» прошёл бы)."""
    assert abs(p_absent(T_DATES, 10, HUGE_AT) - p_absent(T_DATES, 1, HUGE_AT)) > 0.05


def test_dp_matches_project_generator_directly() -> None:
    """Сама динамика p_absent — не из кода автора: проверена на прямых индексах `boot.stationary_indices` (блок 10, T = 40)."""
    idx = boot.stationary_indices(T_DATES, 10, 20000, np.random.default_rng(1))
    assert abs(float((idx == HUGE_AT).any(axis=1).mean()) - (1 - p_absent(T_DATES, 10, HUGE_AT))) < 0.012


MUT = [
    ("pul_vmesto_srednego_po_bumagam", "((W @ A) / (W @ P)).mean(axis=1)", "((W @ A).sum(axis=1) / (W @ P).sum(axis=1))", assert_boot_oracle),
    ("dlina_bloka_ignoriruetsya", "boot.stationary_indices(T, block, min(CHUNK, B - s), rng)", "boot.stationary_indices(T, 1, min(CHUNK, B - s), rng)", assert_boot_block),
    ("schetchik_ne_toy_daty", "k.append(W[:, j])", "k.append(W[:, 0])", assert_count_known),
    ("kratnost_ne_uchtena", "np.stack([np.bincount(r, minlength=T) for r in idx]).astype(float)", "np.stack([np.bincount(r, minlength=T) > 0 for r in idx]).astype(float)", assert_boot_oracle),
]


@pytest.mark.parametrize(("name", "old", "new", "check"), MUT, ids=[m[0] for m in MUT])
def test_mutants_of_verifier_are_caught(tmp_path, name, old, new, check) -> None:
    check(B)  # оригинал проходит
    with pytest.raises(AssertionError):
        check(mutant(tmp_path, B, old, new))


def test_mutant_fragment_missing_fails_loudly(tmp_path) -> None:
    """Мутант не может молча не подставиться: нет фрагмента — тест падает."""
    with pytest.raises(AssertionError, match="замена не найдена"):
        mutant(tmp_path, B, "этого фрагмента нет в модуле", "x")
