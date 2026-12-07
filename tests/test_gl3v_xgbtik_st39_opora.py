"""st39 (ИТ-Л3): ряд опоры `lxc62g` на расширенной панели (до 03.02.2026) — синтетика с известными ответами. Прежние строки ряда побитно прежние при расширении; опора строк 2026 года не зависит от целей,
закрытых в 2026 году (якорь 2026 обучен на парах с целью до 01.01.2026); запись/чтение ряда с sha256. Мутант (пойман): «якорь 2026 обучен на строках с целью в 2026 году» (граница обучения сдвинута на год вперёд)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.xgbtik import st25_synt as SY, st31_reg as G, st39_data as D, st39_opora as O

TICKERS = ("AAA", "BBB", "CCC")
J26 = pd.Timestamp("2026-01-01")


@pytest.fixture(scope="module")
def panels():
    big = SY.synthetic_panel(tickers=TICKERS, start="2014-06-09", end="2026-03-06")
    new = D.cut(big)
    old = D.cut(big, pd.Timestamp("2025-12-31"))
    return big, old, new


def test_old_rows_bitwise_after_extension(panels):
    _, old, new = panels
    for h in (1, 5, 22):
        r = O.compare(O.build(new, h), O.build(old, h))
        assert r["same"] == r["old"] == len(old) and r["new_rows"] == len(new) - len(old) and r["new_with"] == r["new_rows"]


def future_free(new: pd.DataFrame, h: int, build=O.build) -> bool:
    """Детектор: цели, закрытые в 2026 году (у строк декабря 2025 и 2026 года), испорчены — опора ВСЕХ строк (в том числе 2026 года) осталась побитно прежней."""
    bad = new.copy()
    late = (bad[f"tp{h}"] >= J26).to_numpy()
    assert late.sum() > 50
    bad.loc[late, f"y{h}"] = bad.loc[late, f"y{h}"] * 7.0
    return bool(np.array_equal(build(bad, h)["opora"].to_numpy(), build(new, h)["opora"].to_numpy(), equal_nan=True))


def test_2026_opora_does_not_depend_on_targets_closed_in_2026(panels):
    _, _, new = panels
    assert future_free(new, 5)
    y26 = (new["date"] >= J26).to_numpy()
    assert y26.sum() > 50 and np.isfinite(O.build(new, 5).loc[y26, "opora"]).all()


def test_2026_opora_does_depend_on_2025_targets(panels):
    _, _, new = panels
    h = 5
    base = O.build(new, h)
    bad = new.copy()
    m = ((bad[f"tp{h}"] >= pd.Timestamp("2025-06-01")) & (bad[f"tp{h}"] < J26)).to_numpy()
    bad.loc[m, f"y{h}"] = bad.loc[m, f"y{h}"] * 7.0
    y26 = (new["date"] >= J26).to_numpy()
    assert not np.array_equal(O.build(bad, h).loc[y26, "opora"].to_numpy(), base.loc[y26, "opora"].to_numpy())  # проверка не пустая: цели 2025 года входят в обучение якоря 2026


def test_mutant_anchor_2026_trained_with_2026_targets_is_caught(panels, monkeypatch):
    from models_v2.gl3v.xgbtik import st34_engine as E
    _, _, new = panels
    orig = G.train_mask

    def mutant(date, tp, base, d, graph, win):
        return orig(date, tp, base, d + pd.DateOffset(years=1), graph, win)  # якорь 2026 видит пары с целью до 01.01.2027

    monkeypatch.setattr(G, "train_mask", mutant)
    build = lambda p, h: E.forecast(p, "lxc62g", h, None, check=lambda *a, **k: None)[0]  # noqa: E731  (сторож `PitError` отключён: мутанта ловит детектор, а не сторож)
    assert not future_free(new, 5, build)  # на мутанте опора зависит от целей 2026 года; без мутанта детектор истинен (тест выше)
    monkeypatch.setattr(G, "train_mask", orig)
    assert future_free(new, 5, build)


def test_write_and_load_roundtrip_with_sha(panels, tmp_path):
    _, _, new = panels
    out = O.write_all(new, tmp_path)
    assert [h for h, _, _ in out] == [1, 5, 22] and all(n == len(new) for _, n, _ in out)
    f = tmp_path / "opora_lxc62g_h5.parquet"
    pd.testing.assert_frame_equal(O.load(5, tmp_path), O.build(new, 5), check_exact=True)
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="sha256"):
        O.load(5, tmp_path)
