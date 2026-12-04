"""В3-H1B: поправка уровня TR-ряда (правило (24)): множитель по закрытым парам, правило выбора, отказ на кадрах с t⁺ > 2021. Синтетика."""
import numpy as np
import pandas as pd
import pytest

from models_v2.gl3v.kal import pit
from models_v2.gl3v.lgbm_h1b import calib
from models_v2.gl3v.t3c10 import spec as c10


def test_variants_equal_card_order():
    assert calib.VARIANTS == tuple(c10.CALS)


def test_pit_check_clean_on_real_factor_and_catches_pairs_by_date_mutant():
    assert calib.pit_problems() == []

    def by_date(df, v, pools=None):  # мутант «закрытая пара — по дате d, а не по t⁺»
        return pit.factor(df.assign(tp=df["date"]), v, pools)

    bad = calib.pit_problems(by_date)
    assert bad and {b.split(":")[0] for b in bad} >= {"KL1", "KL2", "KL6"}


def test_pit_check_catches_factor_using_whole_sample():
    def whole(df, v, pools=None):
        return np.full(len(df), float(np.exp(np.log(df["rv"] / df["f"]).var() / 2)))

    assert calib.pit_problems(whole, ("KL1",))


def _dev(**acc):
    """Строки правила: accepted ⇒ rel ≥ 0,5, лет ≥ 3, p < 0,10."""
    def mk(m17, ok):
        return {"M17": m17, "rel_pct": 1.0 if ok else 0.1, "years_better": 4, "dm_p1": 0.01}
    return {v: mk(*x) for v, x in acc.items()}


def test_choose_known_answers():
    assert calib.choose(_dev(K1p=(0.2800, False), KL1=(0.2790, False))) == "KL0"  # ничего не принято
    assert calib.choose(_dev(K1p=(0.2781, True), KL1=(0.2763, True))) == "KL1"  # K1p хуже лучшей более чем на 0,5 % — берётся КЛ1 (как у T3c10.TR)
    assert calib.choose(_dev(K1p=(0.27635, True), KL1=(0.2763, True))) == "K1p"  # в допуске 0,5 % — самая простая
    assert calib.choose(_dev(KL2=(0.2770, True), KL1=(0.2768, True))) == "KL1"  # порядок простоты, не порядок словаря


def _frames(late: bool):
    d = pd.bdate_range("2021-01-01", periods=30)
    tp = d + pd.Timedelta(days=(400 if late else 1))
    return [pd.DataFrame({"date": d, "ticker": "A", "rv": 1e-4, "f": 1e-4, "tp": tp}) for _ in range(3)]


def test_rows_dev_refuses_pairs_with_t_plus_after_2021():
    with pytest.raises(AssertionError, match="t⁺ > 31.12.2021"):
        calib.rows_dev(_frames(True), _frames(False))


def test_apply_known_answer_kl0_k1p_and_klN():
    raw = _frames(False)
    assert calib.apply("KL0", raw, raw) is raw
    es = [pd.DataFrame({"date": raw[0]["date"], "ticker": "A", "rv": 1e-4, "f_es": 1e-4 * np.exp(0.3 * (-1) ** np.arange(30)), "step": 2020}) for _ in raw]
    k = calib.apply("K1p", raw, es)  # шаг 2021: множитель из ES-остатков шага 2020 = exp(s²/2)
    s2 = np.var(np.log(1e-4 + 1e-10) - np.log(es[0]["f_es"]), ddof=1)
    assert np.allclose(k[0]["f"], 1e-4 * np.exp(s2 / 2))
    kl = calib.apply("KL1", raw, raw)  # меньше 60 закрытых пар — множитель 1
    assert np.array_equal(kl[0]["f"], raw[0]["f"])


def test_final_has_three_seeds_and_only_frame_keys():
    f = calib.final(_frames(False), _frames(False), "KL0")
    assert sorted(f) == [42, 43, 44] and list(f[42].columns) == calib.KEYS
