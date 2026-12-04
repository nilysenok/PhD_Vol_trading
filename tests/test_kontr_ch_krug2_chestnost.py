"""K8: честность каждого нового вида круга 2 (W01–W12) на синтетическом кубе (3 бумаги, мини-сетка, без сети) и мутанты окна и допуска; W13 не читает цен.

Порча всех цен с первой сессии года Y и порча только первой сессии Y не меняют набор комбинаций, веса, оценки, флаг резерва и допуск бумаги — через тот же код
выбора и допуска, что в счётчике. Мутанты «окно включает последнюю сессию Y−1» и «окно включает год Y» пойманы для каждого вида; для W11/W12 — мутанты допуска
«смотрит результат года Y» и «включает последнюю сессию Y−1».
"""
import pytest

from moex_volatility.kontr.chestnyj import krug2_chestnost as k2c, krug2_dopusk, krug2_sluchajnyj, krug_chestnost as kc, krug_varianty as kv

PO_OTBORU = [v for v in kv.KARTA_2 if v.poisk not in kv.POISKI_BEZ_DANNYH]
S_DOPUSKOM = [v for v in kv.KARTA_2 if v.dopusk]


@pytest.fixture(scope="module")
def stend(tmp_path_factory):
    return kc.Stend(tmp_path_factory.mktemp("stend2"), 2018)


def test_karta_2_trinadcat_variantov_nomera_W01_W13():
    assert [v.nomer for v in kv.KARTA_2] == [f"W{i:02d}" for i in range(1, 14)] and kv.KARTY[2] is kv.KARTA_2
    assert len(PO_OTBORU) == 12 and [v.nomer for v in S_DOPUSKOM] == ["W11", "W12"]


@pytest.mark.parametrize("v", PO_OTBORU, ids=lambda v: v.nomer)
def test_vybor_goda_ne_zavisit_ot_cen_goda_Y(stend, v):
    ok, msg = k2c.proverit(v, stend)
    assert ok, msg


@pytest.mark.parametrize("mutant", list(kc.mutanty()))
@pytest.mark.parametrize("v", PO_OTBORU, ids=lambda v: v.nomer)
def test_mutanty_okna_pojmany_dlya_kazhdogo_novogo_vida(stend, v, mutant):
    assert kc.lovit_mutant(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("mutant", list(krug2_dopusk.mutanty()))
@pytest.mark.parametrize("v", S_DOPUSKOM, ids=lambda v: v.nomer)
def test_mutanty_dopuska_pojmany(stend, v, mutant):
    assert k2c.lovit_mutant_dopuska(v, stend, mutant), f"{v.nomer}: мутант «{mutant}» не пойман"


@pytest.mark.parametrize("v", S_DOPUSKOM, ids=lambda v: v.nomer)
def test_dopusk_chesten_na_chistom_kube_i_pri_porche(stend, v):
    ok, msg = k2c.dopusk_chesten(v, stend)
    assert ok, msg


def test_W13_vybor_ne_chitaet_dannye_i_ne_zavisit_ot_ispolneniya():
    w13 = kv.KARTA_2[-1]
    assert w13.nomer == "W13" and kc.bez_dannyh(w13)                   # kub=None: ни одна цена не читается
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(kc.dvizhok, "seti", kc.mini_seti)
        a = krug2_sluchajnyj.nabor("S1", "SBER", 2022, 7)
        assert a == krug2_sluchajnyj.nabor("S1", "SBER", 2022, 7) and len(set(a)) == 10 and max(a) < 432
        assert a != krug2_sluchajnyj.nabor("S1", "SBER", 2022, 8) and a != krug2_sluchajnyj.nabor("S1", "SBER", 2023, 7)
        assert a != krug2_sluchajnyj.nabor("S1", "GAZP", 2022, 7) and a != krug2_sluchajnyj.nabor("S2", "SBER", 2022, 7)
