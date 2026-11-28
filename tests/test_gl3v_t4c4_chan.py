"""Р4-T4C4: каналы цикла 4 — наиболее точные версии по М17 dev (толкование (57)), не «рекомендованные»; sha рядов сверяется с FIX.

Мутации: выбор версии с максимальным М17 dev; выбор по полю «рекомендованная»; пропуск сверки sha ряда h1.
"""
import pytest

from tests.gl3v_t4c4_helpers import caught, mutant, real

CH = real("chan")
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


@pytest.mark.parametrize("h", [1, 5, 22])
def test_real_fix_declared_channels_are_most_accurate_and_sha_equal(h):
    out = CH.check_versions(h)
    assert {r: o["id"] for r, o in out.items()} == CH.DECLARED[h]
    CH.check_manifest_ids(h)


def test_h5_lightgbm_is_us_l4_not_u5_by_dev():
    """Наиболее точная LightGBM h5 по М17 dev — US.L4 (0,37415), а не T3c5.U5 цикла 3 (0,37657)."""
    best = CH.most_accurate(CH.fix_of(5)["versions"])
    assert best["L"] == "US.L4" and CH.DECLARED[5]["L"] == "US.L4"


def test_sha_mismatch_refused_for_h1_and_h5():
    for h, role, sid, model in ((1, "X", "T2-FULL", "XGBoost"), (5, "L", "US.L4", "LightGBM")):
        fix = CH.fix_of(h)
        v = next(x for x in fix["versions"] if x["series_id"] == sid and x["model"] == model and (x["numbers"] or {}).get("m17_dev") is not None)
        v["series"][CH.SERIES[h][role][0]] = "0" * 64
        with pytest.raises(CH.VersionMismatch):
            CH.check_versions(h, fix)
