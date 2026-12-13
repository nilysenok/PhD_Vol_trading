"""Р4-T4C4: каналы цикла 4 — наиболее точные версии по М17 dev (толкование (57)), не «рекомендованные»; sha рядов сверяется с FIX.

Мутации: выбор версии с максимальным М17 dev; выбор по полю «рекомендованная»; пропуск сверки sha ряда h1.
"""
import pytest

from tests.gl3v_fixt7_indep import m17_of
from tests.gl3v_t4c4_helpers import caught, mutant, real

CH = real("chan")
FA = real("fixarch")
MODEL = {"H": "HAR-J", "X": "XGBoost", "L": "LightGBM"}


def _v(model, sid, dev, rec=False):
    return {"model": model, "series_id": sid, "recommended": rec, "numbers": {"m17_dev": dev}, "series": {}}


def _fix(h: int, swap: bool = False) -> dict:
    """Синтетический FIX: у каждой роли две версии; рекомендованная — не наиболее точная (как у XGBoost h5)."""
    out = []
    for role, model in MODEL.items():
        other = _v(model, "OTHER-" + role, 0.30 if swap else 0.50, rec=True)
        out += [_v(model, CH.DECLARED[h][role], 0.40), other]
    return {"versions": out}


def test_most_accurate_known_answer():
    v = [_v("HAR-J", "a1", 0.5), _v("HAR-C", "a2", 0.4), _v("XGBoost", "b1", 0.3), _v("XGBoost", "b2", None), _v("LightGBM", "c1", 0.2, rec=True), _v("LightGBM", "c2", 0.1)]
    assert CH.most_accurate(v) == {"H": "a2", "X": "b1", "L": "c2"}, "HAR-J и HAR-C — одна роль H; без числа dev версия не участвует; recommended не влияет"


@pytest.mark.parametrize("h", [1, 5, 22])
def test_declared_ids_are_most_accurate_in_synthetic_fix_and_swap_refused(h):
    assert set(CH.check_versions(h, _fix(h), sha=False)) == {"H", "X", "L"}
    with pytest.raises(CH.VersionMismatch):
        CH.check_versions(h, _fix(h, swap=True), sha=False)


def test_mutants_max_instead_of_min_and_recommended_are_caught():
    v = [_v("HAR-J", "a1", 0.5, rec=True), _v("HAR-J", "a2", 0.4)]
    m = mutant("chan", ("m < best[r][0]", "m > best[r][0]"), tag="max_dev")
    assert caught(lambda: _eq(m.most_accurate(v), {"H": "a2"})), "мутант «максимум dev» не пойман"
    m2 = mutant("chan", ("if r not in best or m < best[r][0]:", "if r not in best or v.get(\"recommended\"):"), tag="recommended")
    assert caught(lambda: _eq(m2.most_accurate(v), {"H": "a2"})), "мутант «рекомендованная» не пойман"


def _eq(a, b):
    assert a == b


def _declared_ok(h: int, fa) -> dict:
    """Каналы C4 объявлены наиболее точными в FIX, который отдаёт `fa` (вход цикла C4), sha рядов совпали."""
    out = fa.check_versions(h)
    assert {r: o["id"] for r, o in out.items()} == CH.DECLARED[h]
    fa.check_manifest_ids(h)
    return out


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_fix_declared_channels_are_most_accurate_and_sha_equal(h):
    """Вход C4 — FIX выпуска регистрации (`fixarch`, f9c22c68), не живой FIX (класс № 224 (г))."""
    _declared_ok(h, FA)


@pytest.mark.parametrize("h", [5, 22])
def test_mutant_c4_input_from_live_fix_is_caught(h, monkeypatch):
    """Мутант «вход C4 из живого FIX»: после переиздания R7 живой лидер другой — проверка краснеет; на копии выпуска — зелёная."""
    _declared_ok(h, FA)
    monkeypatch.setattr(FA, "fix_path", CH.fix_path)
    # поимка — именно VersionMismatch (или AssertionError проверки); посторонние исключения не засчитываются
    with pytest.raises((CH.VersionMismatch, AssertionError)):
        _declared_ok(h, FA)


def test_h5_lightgbm_is_us_l4_not_u5_by_dev():
    """Наиболее точная LightGBM h5 выпуска C4 — US.L4 (0,37415), а не T3c5.U5 цикла 3 (0,37657)."""
    versions = FA.fix_of(5)["versions"]
    best = CH.most_accurate(versions)
    assert best["L"] == "US.L4" and CH.DECLARED[5]["L"] == "US.L4"
    m = {v["series_id"]: v["numbers"]["m17_dev"] for v in versions if v["model"] == "LightGBM" and (v["numbers"] or {}).get("m17_dev") is not None}
    assert m["US.L4"] == pytest.approx(0.37415, abs=5e-6) and m["US.L4"] < m["T3c5.U5"] == pytest.approx(0.37657, abs=5e-6)


def _mean_seed_dev(rels, col_of, tp=None):
    import pandas as pd
    out = []
    for rel in rels:
        d = pd.read_parquet(CH.ROOT / rel)
        d = d.merge(tp, on=["date", "ticker"]) if tp is not None else d
        out.append(m17_of(d, col_of, "dev"))
    return sum(out) / len(out)


def test_h5_declared_numbers_equal_independent_recount():
    """Числа FIX выпуска C4 у объявленных каналов h5 = независимый пересчёт М17 dev из рядов (формула `gl3v_fixt7_indep`, модули проекта не вызываются)."""
    import pandas as pd
    out = _declared_ok(5, FA)
    harc = CH.SERIES[5]["H"][0]
    tp = pd.read_parquet(CH.ROOT / harc)[["date", "ticker", "tp"]]
    # H: КЛ1-ряд, одно зерно; X: КЛ1-ряд, среднее по зёрнам f_s0..f_s2; L: КЛ1-ряд C4 `L4_KL1`, среднее по зёрнам
    h = m17_of(pd.read_parquet(CH.ROOT / harc), "f_s0", "dev")
    x = pd.read_parquet(CH.ROOT / CH.SERIES[5]["X"][0])
    xv = sum(m17_of(x, c, "dev") for c in ("f_s0", "f_s1", "f_s2")) / 3
    l4 = pd.read_parquet(CH.ROOT / CH.L4_KL1)
    lv = sum(m17_of(l4, c, "dev") for c in ("f_s0", "f_s1", "f_s2")) / 3
    assert (out["H"]["m17_dev"], out["X"]["m17_dev"], out["L"]["m17_dev"]) == pytest.approx((h, xv, lv), abs=1e-9)
    raw = _mean_seed_dev(CH.SERIES[5]["L"], "f", tp)  # US.L4 без калибровки (окно dev по tp из ряда HAR-C)
    v = next(x for x in FA.fix_of(5)["versions"] if x["series_id"] == "US.L4" and (x["numbers"] or {}).get("m17_dev") is not None)
    assert raw == pytest.approx(v["numbers"]["m17_dev_raw"], abs=1e-9)


def test_sha_mismatch_refused_for_h1_and_h5():
    for h, role, sid, model in ((1, "X", "T2-FULL", "XGBoost"), (5, "L", "US.L4", "LightGBM")):
        fix = CH.fix_of(h)
        v = next(x for x in fix["versions"] if x["series_id"] == sid and x["model"] == model and (x["numbers"] or {}).get("m17_dev") is not None)
        v["series"][CH.SERIES[h][role][0]] = "0" * 64
        with pytest.raises(CH.VersionMismatch):
            CH.check_versions(h, fix)
