"""M3, раздел В: режим «годы до теста» (--period validaciya). Подмена всех цен и позиций с 01.01.2022 в синтетическом кэше не
меняет ни одного числа режима; мутация «обрезка после расчёта статистик» ловится; запись в реестр в режиме запрещена; даты
режима; сверка расчёта показателей с l7_ocenka.ocenit; прогон карточки в режиме (идемпотентность, ключ входов, реестр цел)."""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "diap"))

import l7_ocenka as O  # noqa: E402
import m_krug as K  # noqa: E402
import m_otbor as M  # noqa: E402
import m_rezhim as R  # noqa: E402
import m_validaciya as VD  # noqa: E402
import m_vhody as V  # noqa: E402
import test_m_sintez as S  # noqa: E402

DNI = S.DNI[S.DNI != np.datetime64("2021-12-31")]  # как на бирже: последний торговый день 2021 года — 30.12 (цена 2022 нужна его доходности)
I2022 = int(np.searchsorted(DNI, np.datetime64("2022-01-01")))
TIKERY = ("AAA", "BBB", "CCC")
VARIANTY = ({"strategiya": "S5", "ansambl": 5}, {"strategiya": "S5", "okno": "fiks_do_2021", "ansambl": 5},
            {"strategiya": "S5", "pereotbor": "kvartal", "ansambl": 1}, {"strategiya": "S5", "ob_ekt": "obshchie", "ansambl": 5},
            {"strategiya": "S5", "vybor_ex": "blok", "ansambl": 5}, {"strategiya": "S5", "sostav": "po_srednemu_setki_okna"})


def kesh_iz(podmena, obrezat=True):
    """Кэш на датах DNI; podmena — цены и позиции с 01.01.2022 заменены (скачок, другой путь, случайные позиции)."""
    poz, lr = {}, {}
    for i, t in enumerate(TIKERY):
        c = S.ceny(500 + i, len(DNI))
        if podmena:
            c[I2022:] = c[I2022 - 1] * 3.0 * np.exp(np.cumsum(np.random.default_rng(9).normal(0, 0.03, len(c) - I2022)))
        p = S.pozicii_igr(c)
        if podmena:
            p[:, I2022:] = np.random.default_rng(10 + i).integers(-1, 2, p[:, I2022:].shape)
        poz[t], lr[t] = p, S.lr_iz_cen(c)
    k = S.kesh_iz_rjadov(poz, lr, 20, S.ANAL, S.RAZMERY, {t: DNI for t in TIKERY})
    if obrezat:
        k.konec = R.DATA_OTSECHKI.to_datetime64()
    return k


def chisla(kesh, v, posle_statistik=False):
    """Показатели режима validaciya варианта v. posle_statistik — ПОДЛОЖЕННАЯ ОШИБКА: кэш не обрезан, обрезается только таблица
    позиций перед оценкой (доходность последнего бара считается по цене 2022 года)."""
    v = M.normirovat(v)
    itog = M.pozicii_strategii(kesh, "S5", v, rezhim=R.REZHIM_VALIDACIYA)
    fr = M.tablica_pozicij(kesh, itog, "S5_PivotPoints", "x")
    rf = M.stavka_klyuchevaya()
    if posle_statistik:
        return R.pokazateli_perioda(fr[fr["date"] <= R.KONEC_OCENKI], rf, R.KONEC_OCENKI, R.GODA)
    return R.pokazateli_validacii(fr, rf)


def narushenie(obrezat=True, posle_statistik=False):
    """None, если подмена цен и позиций с 01.01.2022 не меняет ни одного числа режима (шесть показателей, входы, бумаги без позиций)."""
    for v in VARIANTY:
        a = chisla(kesh_iz(False, obrezat), v, posle_statistik)
        b = chisla(kesh_iz(True, obrezat), v, posle_statistik)
        if a != b:
            return f"{v}: {[(k, a[k], b[k]) for k in a if a[k] != b[k]][:2]}"
    return None


def test_m_validaciya_podmena_dannyh_s_2022_ne_menyaet_chisla():
    assert narushenie() is None
    a = chisla(kesh_iz(False), VARIANTY[0])
    assert a["vhodov_vsego"] > 0 and a["bumag_bez_pozicij"] < 3  # проверка не пустая: что-то торгуется


def test_m_validaciya_myutaciya_obrezka_posle_statistik_lovitsya():
    assert narushenie() is None
    assert narushenie(obrezat=False, posle_statistik=True) is not None, "тест не поймал обрезку после расчёта статистик"


def test_m_validaciya_kesh_obrezan_do_raschyotov():
    k = kesh_iz(False)
    for t in TIKERY:
        d = k.daty(t)
        assert d.max() <= R.DATA_OTSECHKI.to_datetime64() and len(d) == I2022
        assert k.lr(t)[-1] == 0.0  # доходности последнего бара нужна цена 2022 года — не используется
        assert k.poz("S5", t)[0].shape[1] == len(d) and len(k.ryad(t)[1]) == len(d)
    polnyj = kesh_iz(False, obrezat=False)
    assert polnyj.lr("AAA")[I2022 - 1] != 0.0 and len(polnyj.daty("AAA")) > I2022  # без обрезки — цена 2022 года в доходности


def test_m_validaciya_neobrezannyj_kesh_otkaz():
    with pytest.raises(R.OtkazRezhima):
        R.proverit_kesh(kesh_iz(False, obrezat=False))
    R.proverit_kesh(kesh_iz(False))


def test_m_validaciya_daty_rezhima_i_test_ne_izmenen():
    v = M.normirovat({})
    assert M.daty_pereotbora(v)[0] == pd.Timestamp("2022-01-01") and M.daty_pereotbora(v)[-1] == pd.Timestamp("2026-01-01")
    for per, posl, n in (("god", "2021-01-01", 4), ("polgoda", "2021-07-01", 8), ("kvartal", "2021-10-01", 16)):
        d = M.daty_pereotbora(M.normirovat({"pereotbor": per}), R.REZHIM_VALIDACIYA)
        assert d[0] == pd.Timestamp("2018-01-01") and d[-1] == pd.Timestamp(posl) and len(d) == n
    fiks = M.daty_pereotbora(M.normirovat({"okno": "fiks_do_2021"}), R.REZHIM_VALIDACIYA)
    assert fiks == [pd.Timestamp("2018-01-01")]  # одни параметры на весь период — по данным до 01.01.2018
    assert M.daty_pereotbora(M.normirovat({"okno": "fiks_do_2021"})) == [pd.Timestamp("2022-01-01")]


def test_m_validaciya_tablica_s_2022_otkaz():
    k = kesh_iz(False, obrezat=False)
    itog = M.pozicii_strategii(k, "S5", M.normirovat({"strategiya": "S5", "ansambl": 5}))
    with pytest.raises(R.OtkazRezhima):
        R.pokazateli_validacii(M.tablica_pozicij(k, itog, "S5_PivotPoints", "x"), M.stavka_klyuchevaya())


def test_m_validaciya_pokazateli_sovpadayut_s_l7_ocenit_na_2022_2025():
    k = S.kesh_iz_cen({t: S.ceny(600 + i) for i, t in enumerate(TIKERY)})
    fr = M.vychislit(k, {"strategiya": "S5", "ansambl": 5, "komissiya_otbora": 0.0005})["S5"]
    rf = M.stavka_klyuchevaya()
    ozh = O.ocenit(fr, rf, "S5", O.P1_END)[2]
    got = R.sverka_s_ocenit(fr, rf)
    for key in (*M.POKAZ, "bumag_bez_pozicij"):
        assert got[key] == pytest.approx(float(ozh[key]), abs=1e-12), key
    assert got["vhodov_vsego"] == int(ozh["sdelok_vhodov"])


# --- прогон карточки в режиме: реестр не меняется, идемпотентность, ключ входов ------------------------------------------------
KART_S = {"varianty": {"01": {"gruppa": "база", "otlichie": "—", "pole": {"ansambl": 5}},
                       "02": {"gruppa": "окно", "otlichie": "фикс", "pole": {"okno": "fiks_do_2021", "ansambl": 5}}}}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def test_m_validaciya_zapis_v_reestr_zapreshchena(tmp_path):
    put = tmp_path / "reestr.csv"
    z = [1.0] * 6
    otkl, m, pl = M.mera_strategii(z, [1.0] * 6)
    with pytest.raises(M.ZapisVRezhimeValidacii):
        M.zapisat_reestr(M.normirovat({"strategiya": "S5"}), {"S5": z}, otkl, m, pl, 1, put, rezhim="validaciya")
    assert not put.exists()
    assert M.zapisat_reestr(M.normirovat({"strategiya": "S5"}), {"S5": z}, otkl, m, pl, 1, put)[0]  # обычный режим пишет


def test_m_validaciya_progon_karty_reestr_cel_povtor_bez_dobavleniya_kluch_vhodov(tmp_path, monkeypatch):
    monkeypatch.setattr(K, "zagruzit_kartochku", lambda kartochka: KART_S)
    reestr_do = _sha(M.F_REESTR)
    put, k = tmp_path / "m_validaciya.csv", kesh_iz(False)
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path, strategii=("S5",), kesh=k, put=put)
    stroki = VD.chitat_tablicu(put)
    assert len(stroki) == 2 and list(stroki[0]) == VD.KOLONKI and {r["nomer"] for r in stroki} == {"1", "2"}
    assert all(r["pustoj"] in ("да", "нет") and r["klyuch_vhodov"] for r in stroki)
    ozh = chisla(k, K.opisanie(KART_S, "01", "S5"))
    assert float(stroki[0]["sharpe_ew"]) == pytest.approx(ozh["sharpe_ew"]) and int(stroki[0]["vhodov_vsego"]) == ozh["vhodov_vsego"]
    VD.zapustit_validaciyu("KX", 1, 0, tmp_path, strategii=("S5",), kesh=k, put=put)  # повтор — ничего не добавляет
    assert len(VD.chitat_tablicu(put)) == 2
    assert _sha(M.F_REESTR) == reestr_do  # реестр попыток не тронут
    stroka_do = put.read_bytes()
    nastoyashchaya = V.vhody
    monkeypatch.setattr(V, "vhody", lambda *a, **kw: {**nastoyashchaya(*a, **kw), "stavka": "другая"})
    with pytest.raises(V.OtkazVhodov, match="stavka"):
        VD.zapustit_validaciyu("KX", 1, 0, tmp_path, strategii=("S5",), kesh=k, put=put)
    assert put.read_bytes() == stroka_do


def test_m_validaciya_pustoj_variant_pomechen(tmp_path):
    z = {k: 0.0 for k in M.POKAZ} | {"vhodov_vsego": 0}
    assert VD.stroka_validacii(1, "08", "S6", "h", z, "k")["pustoj"] == "да"
    assert VD.stroka_validacii(1, "08", "S6", "h", {**z, "vhodov_vsego": 3}, "k")["pustoj"] == "нет"
