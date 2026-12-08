"""Ц65б: подложенные ошибки М1…М8, М10, М11 для поля `vyhod_plyus` (ДОП9). Каждая — копия модуля из текста файла с одной заменой
(исходный код не трогается). Мутант обязан уронить названную проверку по поведению (те же `prov_*`, что гоняет основной файл на настоящем
модуле); настоящий модуль не падает ни на одной. М9 (бумажный прогон без поля) — в `test_c_c53_vyhod_plyus_dvizhok.py`.

М1 решение по закрытию следующего бара (заглядывание на бар); М2 исполнение на баре решения (по open бара решения, не следующего);
М3 опорная цена — цена входа; М4 опорная цена — open дня выхода; М5 порог игнорируется; М6 знак сравнения перевёрнут;
М7 граница `do` игнорируется; М8 поле в хэше при null (`c_variant`); М10 поле действует при выходе ядра не по `vremya`;
М11 порог в долях вместо процентов.
"""
import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).with_name("test_c_c53_vyhod_plyus.py")
_spec = importlib.util.spec_from_file_location("c53_osnovnoj", _p)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

_REF = 'j = _reshenie(mn, c, a, e, ref, s_mn, do_mn, porog)'
_OPEN_VHOD = 'j = _reshenie(mn, np.concatenate([c, [b["open"].to_numpy(np.float64)[s]]]), a, e, n, s_mn, do_mn, porog)'
_OPEN_VYHOD = 'j = _reshenie(mn, np.concatenate([c, [b["open"].to_numpy(np.float64)[a]]]), a, e, n, s_mn, do_mn, porog)'

MUTANTY = {  # имя: (замена, проверки, одна из которых обязана упасть — по поведению)
    "M1_reshenie_po_zakrytiyu_sleduyushchego": (("np.log(c[j] / c[ref])", "np.log(c[min(j + 1, len(c) - 1)] / c[ref])"),
                                                 {"vtoroj_bar", "zaglyadyvanie"}),
    "M2_ispolnenie_na_bare_resheniya": (("nov[j + 1:e + 1] = 0.0", "nov[j:e + 1] = 0.0"), {"izvestnyj_otvet", "ispolnenie_po_otkrytiyu"}),
    "M3_opora_cena_vhoda": ((_REF, _OPEN_VHOD), {"opornaya_cena"}),
    "M4_opora_open_dnya_vyhoda": ((_REF, _OPEN_VYHOD), {"opornaya_cena"}),
    "M5_porog_ignoriruetsya": (("np.log(c[j] / c[ref]) >= porog", "True"), {"porog_ne_dostignut", "opornaya_cena"}),
    "M6_znak_perevernut": (("np.log(c[j] / c[ref]) >= porog", "np.log(c[j] / c[ref]) <= porog"), {"izvestnyj_otvet", "granica_poroga"}),
    "M7_do_ignoriruetsya": (("s <= mn[j] < do", "s <= mn[j]"), {"granicy_s_do"}),
    "M10_pole_pri_vyhode_yadra_ne_po_vremya": ((" or kod[e] != VREMYA", ""), {"usloviya"}),
    "M11_porog_v_dolyah": (('float(vp["porog_pct"]) / 100.0', 'float(vp["porog_pct"])'), {"porog_v_procentah"}),
}


def upavshie(VR):
    res = set()
    for imya, f in T.PROVERKI.items():
        try:
            f(VR)
        except AssertionError:
            res.add(imya)
    return res


def test_nastoyashchij_modul_ne_padaet():
    assert upavshie(T.zagruzit()) == set()


@pytest.mark.parametrize("imya", sorted(MUTANTY))
def test_mutant_lovitsya(imya):
    zamena, ozhidaemye = MUTANTY[imya]
    padaet = upavshie(T.zagruzit(zamena=[zamena]))
    assert ozhidaemye <= padaet, f"{imya}: ожидали падение {sorted(ozhidaemye)}, упали {sorted(padaet)}"


def test_m8_pole_v_hashe_pri_null():
    staroe = ("    if opisanie.get(\"vyhod_plyus\") is not None:  # Ц65а: ДОП9\n"
              "        kanon[\"vyhod_plyus\"] = _vyhod_plyus(opisanie[\"vyhod_plyus\"], opisanie, kanon)")
    novoe = ("    if \"vyhod_plyus\" in opisanie:\n"
             "        kanon[\"vyhod_plyus\"] = None if opisanie[\"vyhod_plyus\"] is None else _vyhod_plyus(opisanie[\"vyhod_plyus\"], opisanie, kanon)")
    T.prov_hash_null(T.zagruzit("c_variant"))
    with pytest.raises(AssertionError):
        T.prov_hash_null(T.zagruzit("c_variant", [(staroe, novoe)]))
