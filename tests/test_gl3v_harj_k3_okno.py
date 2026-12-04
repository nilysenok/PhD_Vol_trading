"""HARJ-K3, окно S4-k по существу (закрывает мутант «окно S4-2: 2 → 3» и родственные): (1) длины окон ступеней сверяются с текстом карточки `LESTNICA_KRUG3.md` (число лет в описании и годы
Y−a…Y−b в последнем столбце), не с константами кода; остальные ступени — расширяющееся окно; (2) прогноз ступени S4-k равен независимой оценке по ровно k последним годам обучения (годы a−1−k…a−2, k из карточки)
и отличается от оценки по k−1 и k+1 годам. Сети и реальных данных нет."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.harj_k3 import k3_dvizhok as D, k3_spec as S
from tests.test_gl3v_harj_k3_kit import prep, raw_panel

ROW = re.compile(r"^\| K3\.(\S+) \| ([^|]*)\|.*\| ([^|]*) \|\s*$")
YEARS = re.compile(r"Y−(\d+)…Y−(\d+)")


def card_windows() -> dict:
    """{ступень: окно в годах или None}: строки таблицы ступеней карточки; число лет — из описания, проверка по годам Y−a…Y−b последнего столбца."""
    out = {}
    for line in S.CARD.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if not m or m.group(1) in out:
            continue
        n, what, years = m.group(1), m.group(2), m.group(3)
        k = re.search(r"(\d+) (?:года|лет)", what) if n.startswith("S4-") else None
        if k:
            lo, hi = YEARS.search(years).groups()
            assert int(lo) - int(hi) + 1 == int(k.group(1)), f"{n}: описание и годы карточки расходятся"
            out[n] = int(k.group(1))
        elif n in {s.n for s in S.STEPS}:
            out[n] = None
        else:
            continue
    return out


def test_spec_windows_match_card():
    card = card_windows()
    assert {"S4-2": 2, "S4-3": 3, "S4-4": 4}.items() <= card.items(), f"карточка: {card}"
    assert set(card) == {s.n for s in S.STEPS}, "состав ступеней карточки ≠ кода"
    assert {s.n: s.window for s in S.STEPS} == card, f"окна кода {({s.n: s.window for s in S.STEPS})} ≠ карточка {card}"


@pytest.fixture(scope="module")
def panel():
    return prep(raw_panel(seed=5, scale=True), "dev")


def reference(p: pd.DataFrame, st: S.St, h: int, k: int) -> pd.DataFrame:
    """Независимая оценка: обучение бумаги якоря a — строки с датой в годах a−1−k…a−2 (полные окна, цель есть); тест — год a; OLS по бумаге."""
    X, ok = D.design(p, st)
    y = p[f"y{h}"].to_numpy(dtype=float)
    yt = np.log(np.where(np.isfinite(y), y, 1.0) + S.EPS)
    yr, tk, tp = p["date"].dt.year.to_numpy(), p["ticker"].to_numpy(), p[f"tp{h}"]
    base = ok & np.isfinite(y) & ~tp.isna().to_numpy()
    rows = []
    for a in S.DEV_YEARS:
        for t in S.TICKERS:
            tr = np.flatnonzero(base & (tk == t) & (yr >= a - 1 - k) & (yr <= a - 2))
            te = np.flatnonzero(base & (tk == t) & (yr == a))
            b = np.linalg.lstsq(np.column_stack([X[tr], np.ones(len(tr))]), yt[tr], rcond=None)[0]
            rows.append(pd.DataFrame({"date": p["date"].to_numpy()[te], "ticker": t, "f": np.clip(np.exp(np.column_stack([X[te], np.ones(len(te))]) @ b), S.EPS, None)}))
    return pd.concat(rows).sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)


@pytest.mark.parametrize("n", ["S4-2", "S4-3", "S4-4"])
def test_forecast_equals_estimate_on_exactly_k_last_years(panel, n):
    k = card_windows()[n]  # окно — из карточки, не из кода
    fr, _ = D.forecast(panel, S.BY_N[n], 5, "dev", excl=False)
    fr = fr.sort_values(["ticker", "date"], kind="stable").reset_index(drop=True)
    ref = reference(panel, S.BY_N[n], 5, k)
    assert len(fr) == len(ref) and (fr["date"].to_numpy() == ref["date"].to_numpy()).all()
    assert np.allclose(fr["f"], ref["f"], rtol=1e-7), f"{n}: прогноз ≠ оценке по ровно {k} последним годам, max отн. {np.max(np.abs(fr['f'] / ref['f'] - 1)):.2e}"
    for other in (k - 1, k + 1):  # тест имеет силу: соседние окна дают иной прогноз
        assert not np.allclose(fr["f"], reference(panel, S.BY_N[n], 5, other)["f"], rtol=1e-4), f"{n}: окно {other} неотличимо от {k}"
