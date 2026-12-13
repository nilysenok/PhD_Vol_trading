"""Р4-STATKL (дефект 1 `VERIFY_R4C.md`): база DM берётся с КЛ версии из манифеста FIX — единым путём для всех версий (толкования (59), (61), (67)).

Причина дефекта (воспроизведена `test_mutation_*`): `series.version_files` для версии с КЛ ≠ КЛ0 без файла `KAL.*` возвращал исходные ряды —
у US.L4 (h5) это сырой ряд (М17 full 0,7631 вместо 0,6328), у T1S.S1 (h1) — три файла сразу (KL0 dev, KL1 dev, KL1 full) как «зёрна».
Тест на реальных рядах: М17 каждой версии манифеста через `version_frames` равен числу манифеста."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.common import m17
from models_v2.gl3v.kal import calc as kcalc
from models_v2.gl3v.stat import core, series as S

CASES = [(h, v["series_id"], v["kl"], w, key) for h in (1, 5, 22) for v in S.fix_versions(h)
         for w, key in (("dev", "m17_dev"), ("full", "m17_full")) if v["numbers"].get(key) is not None
         and not (w == "full" and v["series_id"] == "T3c3.F3")]  # F3 full: файла full нет в манифесте — `OVERRIDE` (67), см. test_final_rows


def m17_of(v: dict, w: str) -> float:
    fr = S.version_frames(v, w)
    L = core.pair_losses(fr, fr, int(v["h"]), w)
    return float(m17.m17(m17.per_ticker(L, ["b"], sorted(L["year"].unique())))["b"])


def tol(x: float) -> float:
    return 1e-9 if len(repr(x)) > 8 else 6e-5  # часть чисел манифеста записана с 4 знаками


@pytest.mark.parametrize("h,sid,kl,w,key", CASES, ids=[f"h{c[0]}-{c[1]}-{c[2]}-{c[3]}" for c in CASES])
def test_version_m17_equals_manifest_with_its_kl(h, sid, kl, w, key):
    v = S.find_version(h, sid, kl)
    assert abs(m17_of(v, w) - v["numbers"][key]) <= tol(v["numbers"][key]), (sid, kl, w)


def v_of(h, sid, kl):
    return S.find_version(h, sid, kl)


def test_mutation_raw_series_for_calibrated_version_is_caught(monkeypatch):
    """Мутант прежнего кода: КЛ без файла КЛ не применяется (US.L4 = сырой ряд) — М17 расходится с манифестом (0,7631 вместо 0,6328)."""
    monkeypatch.setattr(S, "calibrate_raw", lambda frames, h, kl: frames)
    v = v_of(5, "US.L4", "KL1")
    assert abs(m17_of(v, "full") - 0.7631436551480766) < 1e-9
    assert abs(m17_of(v, "full") - v["numbers"]["m17_full"]) > 0.1


def test_mutation_all_files_as_seeds_is_caught(monkeypatch):
    """Мутант прежнего кода: версия без `KAL.*` читает все файлы манифеста как зёрна (T1S.S1: KL0 dev + KL1 dev + KL1 full)."""
    monkeypatch.setattr(S, "_kl_files", lambda v, w: [])
    v = v_of(1, "T1S.S1", "KL1")
    assert len(S.version_frames(v, "dev")) == 3
    assert abs(m17_of(v, "dev") - v["numbers"]["m17_dev"]) > 1e-3


def test_h_of_from_field_and_from_series_names():
    assert S.h_of({"h": 5, "series": []}) == 5
    assert S.h_of({"series": ["data/regen/gl3v/U/Us.L4.h5.s42.parquet", "data/regen/gl3v/U/Us.L4.h5.s43.parquet"]}) == 5
    assert S.h_of({"series": ["data/regen/gl3v/T1/T1-U5-K6x0_h22.parquet"]}) == 22
    with pytest.raises(S.NoSeries):
        S.h_of({"series": ["a.h1.parquet", "b.h5.parquet"], "series_id": "x"})


def test_calibrate_raw_known_answer_kl1_closed_pairs_only(monkeypatch):
    """КЛ1: c_d = exp(var(ln(rv/f) по парам t⁺ ≤ d)/2), пока пар < 60 — 1. Независимая формула; мутант «все пары» (будущее) даёт другое c."""
    h, n = 5, 300
    dates = pd.bdate_range("2017-01-02", periods=n)
    tp = pd.Series(dates).shift(-h)
    P = pd.DataFrame({"date": dates, "ticker": "A", f"tp{h}": tp.fillna(dates[-1] + pd.Timedelta(days=30)).to_numpy()})
    monkeypatch.setattr(kcalc, "_tp_table", lambda: P)
    rng = np.random.default_rng(3)
    rv = np.exp(rng.normal(-1, 0.3, n))
    e = rng.normal(0.0, 0.1 + 0.4 * np.arange(n) / n)  # разброс растёт: «все пары» и «закрытые» различимы
    f = rv * np.exp(-e)
    fr = pd.DataFrame({"date": dates, "ticker": "A", "rv": rv, "f": f})
    out = S.calibrate_raw([fr], h, "KL1")[0]
    for i in (10, 100, 250, 299):
        k = max(i - h + 1, 0)  # пары j ≤ i − h закрыты к дате i
        c = np.exp(np.var(e[:k], ddof=1) / 2) if k >= 60 else 1.0
        assert out["f"].iloc[i] == pytest.approx(f[i] * c, rel=1e-12), i
    allp = np.exp(np.var(e, ddof=1) / 2)
    assert abs(out["f"].iloc[100] - f[100] * allp) > 1e-6  # мутант «КЛ по всем парам» отличим
