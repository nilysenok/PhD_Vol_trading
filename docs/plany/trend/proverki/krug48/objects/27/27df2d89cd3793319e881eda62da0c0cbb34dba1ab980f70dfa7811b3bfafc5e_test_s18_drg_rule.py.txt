"""RG, T1 (K1 `drg_rule`): известный ответ метки, независимый оракул, отказы, build / shift, сверка с признаком f `dre_dx_feat` на 2198 реальных датах (только чтение, ряды на диск не пишутся)."""
from __future__ import annotations

import numpy as np
import pytest
import s18_drg_checks as C
import s18_drg_helpers as H

from models_v2.s18 import drg_rule as R


@pytest.fixture(scope="module", autouse=True)
def guard():
    before = H.guard_snapshot()
    yield
    assert H.guard_snapshot() == before, "тесты изменили боевые артефакты"


def test_known_answer_and_oracle():
    C.check_known(R)
    C.check_oracle(R)


def test_equality_and_ties_present_in_random_series():
    """Проверка не пуста: в случайных рядах есть равенства RV_d = q (строгое «>» отличимо от «≥») и даты без пары."""
    eq = nopair = 0
    for seed in (42201, 42202, 42203):
        L = R.labels(*H.rand_series(seed))
        eq += int((np.isfinite(L["q"]) & (L["rv_d"] == L["q"])).sum())
        nopair += int((L["lab"] == "нет RV_d").sum())
    assert eq >= 5 and nopair >= 10


def test_build_and_shift_known_answer():
    C.check_build(R)
    C.check_shift(R)


def test_switch_is_bitwise_copy_and_refuses():
    rng = np.random.default_rng(42211)
    a, b = rng.random(500) + 1, rng.random(500) + 1
    top = rng.random(500) < 0.4
    F, src = R.switch(top, a, b, "DRe", "W9")
    assert np.array_equal(F.view(np.int64), np.where(top, a, b).view(np.int64)) and (src == np.where(top, "DRe", "W9")).all()
    for bad in (lambda: R.switch(top.astype(int), a, b), lambda: R.switch(top[:-1], a, b), lambda: R.switch(top, a[:-1], b)):
        with pytest.raises(SystemExit):
            bad()


@pytest.mark.parametrize("mk", [
    lambda: (lambda d, tp, rv: (d, tp[::-1], rv))(*H.series(70, lambda i: 1.0)),                                         # t⁺ не возрастает
    lambda: (lambda d, tp, rv: (d, np.r_[tp[:5], tp[4:5], tp[6:]], rv))(*H.series(70, lambda i: 1.0)),                  # равный t⁺
    lambda: (lambda d, tp, rv: (d, tp, np.where(np.arange(70) == 10, np.nan, rv)))(*H.series(70, lambda i: 1.0 + i)),   # NaN в истории
    lambda: (lambda d, tp, rv: (d, tp, np.where(np.arange(70) == 10, np.inf, rv)))(*H.series(70, lambda i: 1.0 + i)),
    lambda: (lambda d, tp, rv: (d, tp, rv[:-1]))(*H.series(70, lambda i: 1.0)),                                          # длины
    lambda: (np.array([], "datetime64[ns]"), np.array([], "datetime64[ns]"), np.array([])),                              # пусто
    lambda: (lambda d, tp, rv: (np.where(np.arange(70) == 3, np.datetime64("NaT"), d), tp, rv))(*H.series(70, lambda i: 1.0)),
])
def test_labels_refuses(mk):
    d, tp, rv = mk()
    with pytest.raises(SystemExit):
        R.labels(d, tp, rv)


@pytest.fixture(scope="module")
def real():
    from models_v2.s18 import dre_dx_feat as FE
    D = R.load()
    ft = FE.features(dict(d=D["d"], tp=D["tp"], rv=D["rv"], F0=D["W9"], Fe=D["DRe"], Fr=D["DRr"], x=np.ones(len(D["d"]))))
    return D, ft["lab"]["f"], ft["rvd"]


def test_real_labels_equal_feature_f_on_2198_dates(real):
    D, f, rvd = real
    assert len(D["d"]) == 2198 and C.vs_f(R, D, f)
    L = R.labels(D["d"], D["tp"], D["rv"])
    assert (int(L["top"].sum()), int((L["lab"] == "мало истории").sum()), int((L["lab"] == "нет RV_d").sum())) == (528, 60, 2)
    assert np.array_equal(np.nan_to_num(L["rv_d"], nan=-1.0).view(np.int64), np.nan_to_num(rvd, nan=-1.0).view(np.int64))
    assert R.dx_bad(L, D["DRe"], D["W9"], R.Paths().dx) == []
    assert [str(x)[:10] for x in D["d"][L["lab"] == "нет RV_d"]] == ["2018-01-03", "2022-04-29"]
    assert int((L["top"] & (D["DRe"] != D["W9"])).sum()) == 384


def test_real_build_rows_are_bitwise_copies_and_shift(real):
    D, _, _ = real
    fr = R.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])
    assert R.series_bad(fr, D) == []
    top = fr["RG-e"]["label"].to_numpy(object) == "верх"
    for i, key in (("RG-e", "DRe"), ("RG-r", "DRr")):
        assert np.array_equal(fr[i]["F"].to_numpy().view(np.int64), np.where(top, D[key], D["W9"]).view(np.int64))
    s = fr["RG-s"]
    assert (s["src"].to_numpy(object)[:252] == "W9").all() and s["d_lab"].isna().to_numpy()[:252].all() and not s["d_lab"].isna().to_numpy()[252:].any()
    exp = np.where(np.r_[np.zeros(252, bool), top[:-252]], D["DRe"], D["W9"])
    assert np.array_equal(s["F"].to_numpy().view(np.int64), exp.view(np.int64))
    assert (s["d_lab"].to_numpy()[252:] == D["d"][:-252]).all() and (s["label"].to_numpy(object)[252:] == fr["RG-e"]["label"].to_numpy(object)[:-252]).all()


def test_real_series_bad_catches_tampering(real):
    D, _, _ = real
    fr = R.build(D["d"], D["tp"], D["rv"], D["W9"], D["DRe"], D["DRr"])
    e = fr["RG-e"]
    i = int(np.flatnonzero(e["src"].to_numpy(object) == "DRe")[0])
    e.loc[i, "F"] = np.nextafter(e.loc[i, "F"], 9.0)             # один бит
    assert any("RG-e" in m for m in R.series_bad(fr, D))
