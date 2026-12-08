"""Ц43б: подложенные ошибки М1…М11 для поля `ryad_signala` (ДОП8). Каждая — копия модуля из текста файла с одной заменой (код не трогается).
Мутант обязан уронить названный тест (проверка по поведению: те же `prov_*`, что гоняет основной файл на настоящем модуле);
настоящий модуль не падает ни на одной проверке.

М1 индекс берётся на шаг сетки позже (заглядывание на бар); М2 бумага входит в свой индекс; М3 уровни по текущему дню вместо прошлого;
М4 отношение цен вместо разности логарифмов; М5 `sdvig` игнорируется; М6 бумага без бара входит в среднее нулём (делитель — все бумаги);
М7 поле в хэше при `null` (`c_variant`); М8 вход и результат считаются по ряду x вместо цены (`c_dvizhok`); М9 бумажный прогон `otbor_bumag` без поля
(`c_dvizhok`); М10 событие без условия x[t−1] ≤ X (любой бар выше уровня); М11 ключ кэша индекса без закрытий (устаревший кэш).
"""
import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).with_name("test_c_c33_ryad_signala.py")
_spec = importlib.util.spec_from_file_location("c33_osnovnoj_mut", _p)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)
_pd = Path(__file__).with_name("test_c_c33_ryad_signala_dvizhok.py")
_spec2 = importlib.util.spec_from_file_location("c33_dvizhok_mut", _pd)
TD = importlib.util.module_from_spec(_spec2)
_spec2.loader.exec_module(TD)

LV = 'lv[b["i_setki"].to_numpy(np.int64), j]'
MUTANTY = {  # имя: (замена в c_ryad_signala, тесты, один из которых обязан упасть — по поведению)
    "M1_indeks_na_shag_pozzhe": ((LV, 'lv[np.minimum(b["i_setki"].to_numpy(np.int64) + 1, len(lv) - 1), j]'),
                                 {"izvestnyj_ryad", "zaglyadyvanie"}),
    "M2_bumaga_v_svoem_indekse": (("ostalnye = [k for k in range(n) if k != j]", "ostalnye = list(range(n))"),
                                  {"izvestnyj_ryad", "bumaga_ne_v_svoem_indekse"}),
    "M3_urovni_po_tekushchemu_dnyu": (('H, L, C = hlc_proshlogo(kadr, "den")',
                                      'H, L, C = (kadr.groupby("den")[k].transform(f).to_numpy(np.float64) '
                                      'for k, f in (("high", "max"), ("low", "min"), ("close", "last")))'),
                                     {"urovni_proshlogo_dnya", "sobytie"}),
    "M4_otnoshenie_cen_vmesto_log": (("np.concatenate([[np.nan], np.diff(np.log(c))])", "np.concatenate([[np.nan], c[1:] / c[:-1]])"),
                                     {"izvestnyj_ryad"}),
    "M5_sdvig_ignoriruetsya": (("if sdvig == 1:", "if False:"), {"sdvig"}),
    "M6_bumaga_bez_bara_nolem": (("m = np.nanmean(rm[:, ostalnye], axis=1)", "m = np.mean(np.nan_to_num(rm[:, ostalnye], nan=0.0), axis=1)"),
                                 {"propusk_bara"}),
    "M10_sobytie_bez_usloviya_pc": (("sobytie = (pc <= X) & (X < x)", "sobytie = X < x"), {"sobytie"}),
    # Ц43в: четыре ошибки из вердикта П23, не меняющие число кандидата К2
    "P23_1_pervoe_izmenenie_nulem": (("np.concatenate([[np.nan], np.diff(np.log(c))])", "np.concatenate([[0.0], np.diff(np.log(c))])"),
                                     {"pervoe_izmenenie"}),
    "P23_2a_nestrogij_proboj_X_le_x": (("sobytie = (pc <= X) & (X < x)", "sobytie = (pc <= X) & (X <= x)"), {"sobytie"}),
    "P23_2b_nestrogoe_predydushchee": (("sobytie = (pc <= X) & (X < x)", "sobytie = (pc < X) & (X < x)"), {"sobytie"}),
    "P23_4_sila_edinica": (("sila = np.where(sobytie, x - X, -1.0)", "sila = np.where(sobytie, 1.0, -1.0)"), {"sobytie"}),
    "M11_klyuch_kesha_bez_zakrytij": (('h.update(np.ascontiguousarray(b["close"].to_numpy(np.float64)).tobytes())', "pass"), {"kesh"}),
}


def upavshie(RSm):
    res = set()
    for imya, f in T.PROVERKI.items():
        try:
            f(RSm)
        except (AssertionError, ValueError, KeyError, IndexError):
            res.add(imya)
    return res


def test_nastoyashchij_modul_ne_padaet():
    assert upavshie(T.zagruzit()) == set()


@pytest.mark.parametrize("imya", sorted(MUTANTY))
def test_mutant_lovitsya(imya):
    zamena, ozhidaemye = MUTANTY[imya]
    padaet = upavshie(T.zagruzit(zamena=[zamena]))
    assert ozhidaemye & padaet, f"{imya}: ожидали падение одного из {sorted(ozhidaemye)}, упали {sorted(padaet)}"


def test_m7_pole_v_hashe_pri_null():
    zamena = ('    if opisanie.get("ryad_signala") is not None:  # Ц43а: ДОП8\n        kanon["ryad_signala"] = _ryad_signala(opisanie["ryad_signala"], opisanie, kanon)',
              '    if "ryad_signala" in opisanie:\n        kanon["ryad_signala"] = None if opisanie["ryad_signala"] is None else _ryad_signala(opisanie["ryad_signala"], opisanie, kanon)')
    T.prov_hash_null(T.zagruzit("c_variant"))
    with pytest.raises(AssertionError):
        T.prov_hash_null(T.zagruzit("c_variant", [zamena]))


def test_m8_vhod_i_rezultat_po_ryadu_lovitsya():
    TD.prov_vhod_i_rezultat_po_cene(TD.zagruzit_dvizhok([]))
    with pytest.raises(AssertionError):
        TD.prov_vhod_i_rezultat_po_cene(TD.zagruzit_dvizhok([TD.M8]))


def test_m9_bumazhnyj_progon_bez_polya_lovitsya():
    TD.prov_bumazhnyj_progon_s_polem(TD.zagruzit_dvizhok([]))
    with pytest.raises(AssertionError):
        TD.prov_bumazhnyj_progon_s_polem(TD.zagruzit_dvizhok([TD.M9]))
