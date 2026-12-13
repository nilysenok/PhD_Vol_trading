"""Л1 (Ж-332), таблица включения `K1S_VKL_H1`: основная колонка — Холм m = 9 как в выпуске (без сигнала равен R11), с сигналом — фактическое m = 3, справочная версия m = 3 рядом.
Мутант: «Холм m = 3 в основной колонке» (по три p на горизонт вместо семейства из девяти) ловится сверкой с `STAT/R11_ZNACH.csv`."""
import numpy as np
import pytest

from models_v2.gl3v.common import stats
from models_v2.gl3v.t4k1u import vkl as V


@pytest.fixture(scope="module")
def O():
    return V.compute()


def test_holm9_known_answer_and_wrong_family_size_refused():
    ps = [0.001, 0.002, 0.003, 0.01, 0.02, 0.03, 0.1, 0.2, 0.5]
    got = V.holm9(ps)
    want = [0.009, 0.016, 0.021, 0.06, 0.1, 0.12, 0.3, 0.4, 0.5]          # (9 − i)·p_(i), i с нуля, рука
    assert got == pytest.approx(want)
    assert V.M_MAIN == 9
    with pytest.raises(V.Refusal):
        V.holm9(ps[:3])                                                    # m = 3 в основной колонке — отказ


def test_main_column_is_m9_without_signal_and_equals_r11(O):
    assert V.reconcile(O) == []
    for w in V.WINDOWS:
        fam = [x for x in O["rows"] + O["other"] if x["variant"] == "без сигнала" and x["window"] == w]
        assert len(fam) == 9 and sorted({x["h"] for x in fam}) == [1, 5, 22]
        assert [x["p_holm_m9"] for x in fam] == pytest.approx(list(stats.holm([x["p_dm"] for x in fam], 9)))
        assert all(x["m_main"] == 9 for x in fam)


def test_with_signal_m9_family_as_in_release_and_reference_m3_next_to_main(O):
    """R14 (Ж-332): с сигналом основная колонка — m = 9 (3 пары h1 с сигналом + 6 пар h5, h22 без сигнала); m = 3 — справочно рядом.
    Ожидание считается из сырых p строк, не литералом (прежнее свойство «m = 3 основной, p_holm_m9 = NaN» закреплял R13)."""
    for w in V.WINDOWS:
        sig = [x for x in O["rows"] if x["variant"] == "с сигналом" and x["window"] == w]
        oth = [x for x in O["other"] if x["variant"] == "без сигнала" and x["window"] == w and x["h"] in (5, 22)]
        assert len(sig) == 3 and len(oth) == 6
        want = stats.holm([x["p_dm"] for x in sig + oth], 9)[:3]
        assert [x["p_holm_m9"] for x in sig] == pytest.approx(list(want))
        assert all(x["m_main"] == V.M_MAIN == 9 and x["m_ref"] == 3 and not np.isnan(x["p_holm_m9"]) for x in sig)
        assert [x["p_holm"] for x in sig] == pytest.approx(list(stats.holm([x["p_dm"] for x in sig], 3)))  # справочно: семейство из 3 моделей h1
    for x in O["rows"]:
        assert x["p_holm"] >= x["p_dm"] and x["p_holm_m9"] != x["p_holm"] if x["variant"] == "без сигнала" else True
    nos = [x for x in O["rows"] if x["variant"] == "без сигнала" and x["window"] == "full"]
    assert all(x["p_holm_m9"] >= x["p_holm"] for x in nos)                 # m = 9 строже m = 3


def test_report_text_has_both_versions_and_missing_pairs():
    md = (V.OUT / "K1S_VKL_H1.md").read_text(encoding="utf-8")
    assert "m = 9" in md and "поправка на 3 сравнения (справочно)" in md and "3 пары h1 с сигналом + 6 пар h5, h22 без сигнала" in md  # R14: «фактическое m = 3» заменено на m = 9 с составом семейства
    assert "Пары без ряда с сигналом" in md and md.count("GJR-GARCH") == 1 and "LSTM" in md and "GRU" in md


def test_mutation_holm_m3_in_main_column_is_caught(monkeypatch):
    honest = V.compute()
    assert V.reconcile(honest) == []

    def per_horizon_m3(ps):                                               # мутант: три p на горизонт, m = 3 (как до Ж-332)
        ps = list(ps)
        return np.concatenate([stats.holm(ps[i:i + 3], 3) for i in (0, 3, 6)])
    monkeypatch.setattr(V, "holm9", per_horizon_m3)
    bad = V.reconcile(V.compute())
    assert bad and any("p Холма (m = 9)" in b for b in bad)


def test_check_is_green_and_reads_only():
    names = ("K1S_VKL_H1.md", "K1S_VKL_H1.csv")
    before = [(V.OUT / n).read_bytes() for n in names]
    assert V.check() == []
    assert before == [(V.OUT / n).read_bytes() for n in names]
