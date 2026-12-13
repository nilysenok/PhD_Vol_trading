"""DEF7 п. 4: определения режимов В9 (терцили RV рынка) и У3 слайда 13 (выше/не выше медианы состояния) записаны явно и воспроизводятся независимой реализацией."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.stat import final, final_h18 as F, final_rows as R, series as SS
from models_v2.gl3v.tab3 import calc, regimes, snap as TS

ROOT = Path(regimes.__file__).resolve().parents[3]
FIX = ROOT / "docs/otchety/gl3v/FIX"


def test_v9_known_answer_window_includes_the_day_and_boundaries():
    m = np.array([1.0, 2.0, 3.0, 4.0, 1.0, 2.0])
    # дата 2: в окне {1,2,3}, q = (1,6667; 2,3333): 3 > q2 → высокий; дата 4: окно {1,2,3,4,1}, q1 = 1,6667: 1 ≤ q1 → низкий
    assert list(regimes.day_regimes(m, min_past=3)) == [-1, -1, 2, 2, 0, 1]
    # значение дня входит в своё окно: окно без текущего дня дало бы для даты 3 порог по {1,2,3} и тот же «высокий», для даты 5 — иной режим
    assert regimes.day_regimes(np.array([5.0, 5.0, 5.0, 5.0]), min_past=3)[2] == 0  # все равны: m ≤ q1 → низкий


def test_u3_known_answer_state_window_is_rows_of_dates_i_minus_h_minus_21_to_i_minus_h():
    r = np.arange(40.0)
    for h in (1, 5):
        st = F.state_series(r, h)
        i = 30
        assert st[i] == pytest.approx(np.mean(r[i - h - 21: i - h + 1]))
        assert np.isnan(st[h + 20]) and np.isfinite(st[h + 21])


def _independent_v9(keys1: pd.DataFrame) -> pd.Series:
    g = keys1.groupby("date")["rv"].mean().sort_index()
    m = g.shift(1)
    out, seen = {}, []
    for d, v in m.items():
        seen.append(v)
        past = np.array([x for x in seen if np.isfinite(x)])
        if not np.isfinite(v) or len(past) < 250:
            out[d] = -1
        else:
            q1, q2 = np.percentile(past, 100 / 3), np.percentile(past, 200 / 3)
            out[d] = 0 if v <= q1 else (2 if v > q2 else 1)
    return pd.Series(out)


@pytest.fixture(scope="module")
def res():
    return calc.all_h(TS.read())


def test_v9_real_labels_equal_independent_and_published_csv(res):
    k1 = res[1]["keys"]
    ref = regimes.labels(k1)
    assert (_independent_v9(k1).reindex(ref.index) == ref).all()
    t = regimes.labels_table(k1)
    pub = pd.read_csv(FIX / "DEF7_V9_LABELS.csv", parse_dates=["date"])
    assert len(pub) == len(t) and (pub["regime"].to_numpy() == t["regime"].to_numpy()).all()
    assert np.allclose(pub[["m", "q1", "q2"]].to_numpy(float), t[["m", "q1", "q2"]].to_numpy(float), rtol=1e-9, equal_nan=True)
    assert (t["regime"] == -1).sum() == 250  # «не определён» — 250 первых дат с историей < 250 значений: то же число, что в BLOCKS (4000 строк)


def test_v9_future_mutation_changes_nothing_in_past_labels(res):
    k = res[1]["keys"].copy()
    k2 = k.assign(rv=np.where(k["date"] >= pd.Timestamp("2022-01-01"), k["rv"] * 50.0, k["rv"]))
    a, b = regimes.labels(k), regimes.labels(k2)
    cut = a.index < pd.Timestamp("2022-01-03")
    assert (a[cut] == b[cut]).all() and not (a[~cut] == b[~cut]).all()


def test_u3_real_labels_equal_published_csv_and_independent():
    shot = json.loads(final.SNAP.read_text(encoding="utf-8"))
    with SS.use_snapshot(shot):
        rows = R.all_rows()
    pub = pd.read_csv(FIX / "DEF7_U3_LABELS.csv", parse_dates=["date"])
    for r in rows:
        if not (r["family"] == "main" and r["window"] == "full" and r["data"] == "да" and r["model"] == "HAR-J"):
            continue
        h, L = r["h"], r["_L"]
        t = F.labels_table(L, h)
        p = pub[pub["h"] == h].reset_index(drop=True)
        assert (p["regime"].to_numpy() == t["regime"].to_numpy()).all()
        assert int((t["regime"] < 0).sum()) == 21 + h + 251  # прогрев: окно 22 даты + 252 значения состояния
        rv = t["rv_day"].to_numpy()
        for i in (400, 1500, 2300):  # независимый пересчёт состояния и режима на трёх датах
            st = rv[i - h - 21: i - h + 1].mean()
            seen = np.array([rv[j - h - 21: j - h + 1].mean() for j in range(h + 21, i + 1)])
            assert (1 if st > np.median(seen) else 0) == t["regime"].iloc[i]
