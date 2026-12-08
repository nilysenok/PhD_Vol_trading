"""Ц32б: подложенные ошибки М1…М7 для поля `vyhod_rost` (ДОП7). Каждая — копия модуля из текста файла с одной заменой (код не трогается).
Мутант обязан уронить названный тест (проверка по поведению: те же `prov_*`, что гоняет основной файл на настоящем модуле);
настоящий модуль не падает ни на одной проверке.

М1а исполнение на баре решения (выход по закрытию растущего бара); М1б то же при достройке позиции (выход позже ядра);
М2 `close >= open`; М3 поле действует и в день входа; М4 `s` игнорируется; М5 срок `do` сдвинут на бар позже;
М6 решение по бару t+1 (заглядывание); М7 поле в хэше при null (`c_variant`).
"""
import importlib.util
from pathlib import Path

import pytest

_p = Path(__file__).with_name("test_c_c23_vyhod_rost.py")
_spec = importlib.util.spec_from_file_location("c23_osnovnoj", _p)
T = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(T)

MUTANTY = {  # имя: (замена, тесты, один из которых обязан упасть — по поведению)
    "M1a_ispolnenie_na_bare_resheniya": (("nov[lb + 1:e + 1] = 0.0", "nov[lb:e + 1] = 0.0"), {"izvestnyj_otvet", "bar_ranshe_s", "zaglyadyvanie"}),
    "M1b_to_zhe_pri_dostrojke": (("nov[e + 1:lb + 1] = np.where(nov[e + 1:lb + 1] != 0.0, nov[e + 1:lb + 1], poz[s])",
                                  "nov[e + 1:lb] = np.where(nov[e + 1:lb] != 0.0, nov[e + 1:lb], poz[s])"), {"vyhod_pozzhe_yadra"}),
    "M2_close_ge_open": (("c[i] > o[i]", "c[i] >= o[i]"), {"close_ravno_open"}),
    "M3_v_den_vhoda": ((" or den[e + 1] == den[s]", ""), {"den_vhoda"}),
    "M4_s_ignoriruetsya": (("mn[i] >= s and c[i] > o[i]", "c[i] > o[i]"), {"bar_ranshe_s"}),
    "M5_do_na_bar_pozzhe": (("mn[a:b + 1] >= do", "mn[a:b + 1] >= do + 10"), {"srok"}),
    "M6_zaglyadyvanie_t_plus_1": (("mn[i] >= s and c[i] > o[i]", "mn[i] >= s and i + 1 <= posl and c[i + 1] > o[i + 1]"), {"zaglyadyvanie"}),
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


def test_m7_pole_v_hashe_pri_null():
    zamena = ("    if opisanie.get(\"vyhod_rost\") is not None:  # Ц32а: ДОП7\n        kanon[\"vyhod_rost\"] = _vyhod_rost(opisanie[\"vyhod_rost\"], opisanie, kanon)",
              "    if \"vyhod_rost\" in opisanie:\n        kanon[\"vyhod_rost\"] = None if opisanie[\"vyhod_rost\"] is None else _vyhod_rost(opisanie[\"vyhod_rost\"], opisanie, kanon)")
    T.prov_hash_null(T.zagruzit("c_variant"))
    with pytest.raises(AssertionError):
        T.prov_hash_null(T.zagruzit("c_variant", [zamena]))
