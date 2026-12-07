"""st39 (ИТ-Л3): расширение матрицы до 03.02.2026 на синтетике с известными ответами. Расширение не меняет прежних строк (признаки и цели, заданные раньше); отсечка `cut` — строк с датой после LIMIT нет, цель с
датой цели после LIMIT пуста; гейт `assert_limit` отказывает по строке с датой или целью позже LIMIT. Мутанты (пойманы): «строка с датой цели после 03.02.2026 в расчёте» (отсечка по дате без обнуления целей);
«расширение меняет прежний признак»."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import snimok, st39_data as D

LIMIT = D.LIMIT
COLS, OWN = ["rv", "a", "b"], ["rv", "a"]


def synth(tmp_path):
    """Два тикера, рабочие дни 2025-11-03 … 2026-03-06 (после LIMIT тоже есть строки — их в расчёт попасть не должно); own — дата как date, pit — как Timestamp."""
    days = pd.bdate_range("2025-11-03", "2026-03-06")
    rng = np.random.default_rng(3)
    parts = [pd.DataFrame({"date": days, "ticker": t, "rv": rng.uniform(1e-4, 1e-3, len(days)), "a": rng.normal(size=len(days)), "b": rng.normal(size=len(days))}) for t in ("AAA", "BBB")]
    full = pd.concat(parts, ignore_index=True)
    own, pit = full[["date", "ticker", "rv", "a"]].copy(), full[["date", "ticker", "b"]].copy()
    own["date"] = own["date"].dt.date
    po, pp = tmp_path / "own.parquet", tmp_path / "pit.parquet"
    own.to_parquet(po, index=False)
    pit.to_parquet(pp, index=False)
    return po, pp, full


def build(po, pp, last: str) -> pd.DataFrame:
    return snimok.build_panel(po, pp, pd.Timestamp(last), COLS, OWN)


def test_cut_known_answer(tmp_path):
    po, pp, full = synth(tmp_path)
    big = build(po, pp, "2026-03-06")
    c = D.cut(big)
    assert c["date"].max() == pd.Timestamp("2026-02-03") and len(c) == int((full["date"] <= LIMIT).sum())
    D.assert_limit(c)
    for h in (1, 5, 22):
        assert c[f"tp{h}"].max() <= LIMIT
        last = c[c["ticker"] == "AAA"].tail(h + 1)
        assert last[f"y{h}"].isna().sum() == h  # последние h строк бумаги без цели, у строки на h дней раньше — цель есть
        assert last[f"y{h}"].iloc[0] == c[c["ticker"] == "AAA"]["rv"].iloc[-1]


def test_mutant_cut_by_date_only_is_caught(tmp_path):
    po, pp, _ = synth(tmp_path)
    big = build(po, pp, "2026-03-06")
    mutant = big[big["date"] <= LIMIT].reset_index(drop=True)  # отсечка по дате без обнуления целей: у последних строк цель в феврале-марте
    with pytest.raises(ValueError, match="дата цели"):
        D.assert_limit(mutant)
    D.assert_limit(D.cut(big))


def test_assert_limit_refuses_late_row_and_half_target(tmp_path):
    po, pp, _ = synth(tmp_path)
    c = D.cut(build(po, pp, "2026-03-06"))
    late = c.copy()
    late.loc[late.index[-1], "date"] = pd.Timestamp("2026-02-04")
    with pytest.raises(ValueError, match="позже"):
        D.assert_limit(late)
    half = c.copy()
    half.loc[half.index[0], "y1"] = np.nan  # цель пуста, дата цели есть
    with pytest.raises(ValueError, match="не на одних строках"):
        D.assert_limit(half)


def test_extension_keeps_old_rows_bitwise_and_adds_targets(tmp_path):
    po, pp, _ = synth(tmp_path)
    old, new = D.cut(build(po, pp, "2025-12-31"), pd.Timestamp("2025-12-31")), D.cut(build(po, pp, "2026-03-06"))
    r = D.compare_old(new, old)
    assert r["same"] == r["old"] == len(old) and r["new_rows"] == len(new) - len(old) > 0
    assert r["added"] == {1: 2, 5: 10, 22: 44}  # последние h строк каждой из двух бумаг получают цель
    assert (new["date"] <= pd.Timestamp("2025-12-31")).sum() == len(old)


def test_mutant_extension_changes_old_feature_is_caught(tmp_path):
    po, pp, _ = synth(tmp_path)
    old, new = D.cut(build(po, pp, "2025-12-31"), pd.Timestamp("2025-12-31")), D.cut(build(po, pp, "2026-03-06"))
    bad = new.copy()
    i = bad.index[(bad["ticker"] == "BBB") & (bad["date"] == pd.Timestamp("2025-12-10"))][0]
    bad.loc[i, "a"] += 1e-9  # расширение изменило признак прежней строки на одну единицу последнего знака порядка 1e-9
    r = D.compare_old(bad, old)
    assert r["same"] == r["old"] - 1
    bad2 = new.copy()
    bad2.loc[bad2.index[(bad2["ticker"] == "AAA") & (bad2["date"] == pd.Timestamp("2025-12-10"))][0], "y1"] += 1e-9  # заданная цель прежней строки изменена
    assert D.compare_old(bad2, old)["same"] == r["old"] - 1


def test_compare_old_refuses_lost_row(tmp_path):
    po, pp, _ = synth(tmp_path)
    old, new = D.cut(build(po, pp, "2025-12-31"), pd.Timestamp("2025-12-31")), D.cut(build(po, pp, "2026-03-06"))
    with pytest.raises(ValueError, match="нет в расширенной"):
        D.compare_old(new.iloc[1:], old)


def test_cut_is_idempotent_and_does_not_touch_early_rows(tmp_path):
    po, pp, _ = synth(tmp_path)
    big = build(po, pp, "2026-03-06")
    c = D.cut(big)
    pd.testing.assert_frame_equal(D.cut(c), c)
    early = big[big["date"] <= pd.Timestamp("2025-12-31")].reset_index(drop=True)  # 31.12 + 22 рабочих дня = 30.01 < LIMIT: у этих строк цели не позже LIMIT, отсечка их не трогает
    pd.testing.assert_frame_equal(c[c["date"] <= pd.Timestamp("2025-12-31")].reset_index(drop=True), early)
