"""K29, G6: ошибки загрузки ключа `sborka` (контракт `KARTOCHKA_19.md`): `sborka` вместе с S1 / S2; пустой список; член — сборка; нет файла члена; `strategiya` вне S1 / S2;
`ves` ≤ 0; один и тот же член дважды в одном списке; плюс лишние ключи и пропуск S1 / S2. Верная карточка загружается; обычная карточка грузится прежним кодом."""
import copy

import pytest

import kontr_pr_k29 as K
from moex_volatility.kontr.pravila import sborka_zagruzka as sz, variant


def _kat(tmp_path):
    return K.napisat(tmp_path / "var", K.karta("d1"), K.karta("d2"))


def _ok():
    return K.sborka("sb", [K.chlen("d1", "S1"), K.chlen("d2", "S1", 0.5)])


def _oshibka(tmp_path, d, fragment):
    kat = _kat(tmp_path)
    K.napisat(kat, d)
    with pytest.raises(variant.VariantOshibka, match=fragment):
        sz.zagruzit(kat / f"{d['id']}.json")


def test_verna_karta_zagruzhaetsya_i_obychnyj_variant_gruzitsya_prezhnim_kodom(tmp_path):
    kat = _kat(tmp_path)
    K.napisat(kat, _ok())
    sb = sz.zagruzit(kat / "sb.json")
    assert isinstance(sb, sz.Sborka) and [c.metka() for c in sb.S1] == ["d1:S1", "d2:S1"] and [c.ves for c in sb.S1] == [1.0, 0.5]
    assert [c.metka() for c in sb.S2] == ["d1:S2", "d2:S2"]
    v = sz.zagruzit(kat / "d1.json")
    assert isinstance(v, variant.Variant) and v == variant.zagruzit(kat / "d1.json") and sz.hesh(v) == variant.hesh(v)


def test_sborka_vmeste_s_S1_ili_S2(tmp_path):
    for k in ("S1", "S2"):
        d = _ok()
        d[k] = K.karta("d1")["S1"]
        _oshibka(tmp_path / k, d, "вместе с S1 / S2")


@pytest.mark.parametrize("kuda", ["S1", "S2"])
def test_pustoj_spisok(tmp_path, kuda):
    d = _ok()
    d["sborka"][kuda] = []
    _oshibka(tmp_path, d, "пустой список")


def test_net_odnogo_iz_spiskov_ili_lishnij_klyuch(tmp_path):
    d = _ok()
    del d["sborka"]["S2"]
    _oshibka(tmp_path / "a", d, "ровно ключи S1 и S2")
    d = _ok()
    d["lishnee"] = 1
    _oshibka(tmp_path / "b", d, "неизвестные ключи")


def test_chlen_sama_sborka(tmp_path):
    kat = _kat(tmp_path)
    K.napisat(kat, K.sborka("vnutr", [K.chlen("d1", "S1")]), K.sborka("sb", [K.chlen("vnutr", "S1")]))
    with pytest.raises(variant.VariantOshibka, match="сама сборка"):
        sz.zagruzit(kat / "sb.json")


def test_net_fajla_chlena(tmp_path):
    d = K.sborka("sb", [K.chlen("net_takogo", "S1")])
    _oshibka(tmp_path, d, "нет файла члена")


@pytest.mark.parametrize("strategiya", ["S3", "s1", "", None, 1])
def test_strategiya_vne_S1_S2(tmp_path, strategiya):
    d = _ok()
    d["sborka"]["S1"][0]["strategiya"] = strategiya
    _oshibka(tmp_path, d, "strategiya")


@pytest.mark.parametrize("ves", [0, -1.0, -0.001, "1", None, True, float("nan")])
def test_ves_ne_polozhitelnyj(tmp_path, ves):
    d = _ok()
    d["sborka"]["S1"][1]["ves"] = ves
    kat = _kat(tmp_path)
    K.napisat(kat, d)
    with pytest.raises(variant.VariantOshibka, match="ves"):
        sz.zagruzit(kat / "sb.json")


def test_odin_i_tot_zhe_chlen_dvazhdy_v_odnom_spiske(tmp_path):
    d = K.sborka("sb", [K.chlen("d1", "S1"), K.chlen("d2", "S1"), K.chlen("d1", "S1", 2.0)])
    _oshibka(tmp_path, d, "член повторён")


def test_odin_variant_s_raznymi_strategiyami_v_odnom_spiske_dopustim(tmp_path):
    kat = _kat(tmp_path)
    K.napisat(kat, K.sborka("sb", [K.chlen("d1", "S1"), K.chlen("d1", "S2")], [K.chlen("d1", "S2")]))
    assert len(sz.zagruzit(kat / "sb.json").S1) == 2


def test_oshibka_v_karte_chlena_ne_glotaetsya_i_lishnie_polya_chlena(tmp_path):
    kat = _kat(tmp_path)
    plohoj = K.karta("d2")
    plohoj["S1"]["vhod"]["okno"] = 1
    K.napisat(kat, plohoj, _ok())
    with pytest.raises(variant.VariantOshibka):
        sz.zagruzit(kat / "sb.json")
    d = copy.deepcopy(_ok())
    d["sborka"]["S1"][0]["lishnee"] = 1
    _oshibka(tmp_path / "x", d, "ровно ключи")
