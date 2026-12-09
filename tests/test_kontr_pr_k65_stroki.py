"""K65: список строк пары (`PARA_PAKET_stroki.json`) совпадает с таблицами записи `PARA_PAKET_do_scheta.md`; каждая строка отличается от пары ровно названными полями; веса сдвигов; мутанты.
Данные не читаются: только карточки `varianty/*.json`."""
import dataclasses
import hashlib
import re

import pytest

from kontr_pr_k65 import PRAVILA
from moex_volatility.kontr.pravila import para_paket_stroki as pst

ZAPIS = (PRAVILA / "PARA_PAKET_do_scheta.md").read_text(encoding="utf-8")
BF, AY = "BF02", "AY06"


def _baza():
    return pst.para_sborka(PRAVILA / "varianty", "BG11", "BI03")


def _spisok():
    return pst.zagruzit(PRAVILA / "PARA_PAKET_stroki.json")


def _imena_zapisi():
    """Имена строк А3 (первый столбец таблицы, через запятую) и Б (первый столбец, без капитала и займа) из записи до счёта."""
    a3 = ZAPIS.split("А3.")[1].split("## Б.")[0]
    sdvigi = [x.strip(" `") for ln in a3.splitlines() if ln.startswith("| ") and not ln.startswith(("| имя", "|---")) for x in ln.split("|")[1].split(",")]
    b = ZAPIS.split("## Б.")[1].split("Итого")[0]
    stroki = [ln.split("|")[1].strip(" `") for ln in b.splitlines() if ln.startswith("| ") and not ln.startswith(("| имя", "|---"))]
    return sdvigi, [x for x in stroki if not x.startswith(("kapital", "zaem"))]


def test_zapis_imena_sovpadayut():
    sdvigi, stroki = _imena_zapisi()
    sp = _spisok()
    assert len(sdvigi) == 15 and len(stroki) == 5
    assert [r["imya"] for r in sp["sdvigi"]] == sdvigi and [r["imya"] for r in sp["stroki"]] == stroki


def _ves(sb, s, chlen):
    return next(c.ves for c in getattr(sb, s) if c.variant.id == chlen)


def test_zapis_vesa_sdvigov():
    """Числа в скобках записи: S1: 0,99 и 1,21; S2: 1,107 и 1,353; дневной 1,26 и 1,54."""
    baza, sp = _baza(), {r["imya"]: r for r in _spisok()["sdvigi"]}
    zhdem = {"ves_razryv_m10": (BF, 0.99, 1.107), "ves_razryv_p10": (BF, 1.21, 1.353), "ves_den_m10": (AY, 1.26, 1.26), "ves_den_p10": (AY, 1.54, 1.54)}
    for imya, (chlen, v1, v2) in zhdem.items():
        sb, _ = pst.primenit(baza, sp[imya]["pravki"])
        assert _ves(sb, "S1", chlen) == pytest.approx(v1) and _ves(sb, "S2", chlen) == pytest.approx(v2), imya
    assert [_ves(baza, s, BF) for s in ("S1", "S2")] == [1.1, 1.23] and _ves(baza, "S1", AY) == 1.4
    sb, _ = pst.primenit(baza, sp["ves_vse_p10"]["pravki"])
    assert (_ves(sb, "S1", BF), _ves(sb, "S2", BF)) == pytest.approx((1.21, 1.353)) and _ves(sb, "S1", AY) == pytest.approx(1.54)


def _ozhidaemye():
    """{имя: префиксы путей, которые обязаны измениться}; других изменений быть не должно. Путь — `сторона.член:сторона.поле`."""
    z = {}
    for n in (15, 25, 30):
        z[f"okno_{n}"] = ["S1.BF02:S1.razryv_otkr.okno", "S1.BF02:S1.razryv_otkr.ili.okno", "S2.BF02:S2.razryv_otkr.okno"]
    for v in ("1300", "1500"):
        z[f"vyhod_{v}"] = [f"{s}.BF02:{s}.razryv_otkr.vyhod_vremya" for s in ("S1", "S2")]
    for imya, chl in (("razryv", (BF,)), ("den", (AY,)), ("vse", (BF, AY))):
        for zn in ("m10", "p10"):
            z[f"ves_{imya}_{zn}"] = [f"{s}.{c}:{s}.#ves" for s in ("S1", "S2") for c in chl]
    for n, put in (("dlinnye_225", "dlinnye"), ("dlinnye_275", "dlinnye"), ("korotkie_175", "korotkie"), ("korotkie_225", "korotkie")):
        z[n] = [f"{s}.BF02:{s}.razryv_otkr.porog_storon.{put}" for s in ("S1", "S2")]
    z["vesa_sborki_1"] = [f"{s}.{c}:{s}.#ves" for s in ("S1", "S2") for c in (BF, AY)]
    z["vse_vesa_1"] = z["vesa_sborki_1"] + [f"{s}.BF02:{s}.ves.{p}" for s in ("S1", "S2") for p in ("mnozhitel", "posle")]
    z["bez_rezhima"] = [f"{s}.AY06:{s}.dop.rezhim_vol_max" for s in ("S1", "S2")]
    z["vhod_pozzhe"] = [f"{s}.AY06:{s}.#ispolnenie" for s in ("S1", "S2")]
    z["bez_dividendov"] = ["dividendy"]
    return z


def proverit_otlichiya():
    """Каждая строка отличается от пары ровно названными полями: каждый названный путь изменился, ничего другого не изменилось."""
    baza, zhdem = _baza(), _ozhidaemye()
    vse = {r["imya"]: r for r in _spisok()["sdvigi"] + _spisok()["stroki"]}
    assert set(vse) == set(zhdem) and len(vse) == 20
    for imya, r in vse.items():
        sb, _ = pst.primenit(baza, r["pravki"])
        raznye = pst.razlichiya(baza, sb)
        assert all(any(p.startswith(x) for x in zhdem[imya]) for p in raznye), (imya, sorted(raznye))
        assert all(any(p.startswith(x) for p in raznye) for x in zhdem[imya]), (imya, sorted(raznye))


def test_kazhdaya_stroka_otlichaetsya_nazvannym_polem():
    proverit_otlichiya()


def test_mutant_lishnee_izmenenie(monkeypatch):
    """Подложенная ошибка: правка поля заодно меняет вес члена — проверка отличий обязана упасть."""
    orig = pst._pole
    monkeypatch.setattr(pst, "_pole", lambda c, put, z: dataclasses.replace(orig(c, put, z), ves=c.ves * 1.01))
    with pytest.raises(AssertionError):
        proverit_otlichiya()


def test_mutant_ves_ne_primenyaetsya(monkeypatch):
    """Подложенная ошибка: умножение весов не выполняется — проверка отличий обязана упасть."""
    sp = _spisok()
    for r in sp["sdvigi"]:
        if r["imya"] == "ves_razryv_p10":
            r["pravki"][0]["mnozhitel"] = 1.0
    monkeypatch.setattr(pst, "zagruzit", lambda path: sp)
    with pytest.raises(AssertionError):
        proverit_otlichiya()


def test_pravki_ne_menyayut_karty_i_ishodnuyu_paru():
    """Правки строятся в памяти: файлы пары и членов, исходная сборка и список строк не меняются."""
    fajly = [PRAVILA / "varianty" / f"{x}.json" for x in ("BG11", "BI03", "BF02", "AY06")] + [PRAVILA / "PARA_PAKET_stroki.json"]
    do = [hashlib.sha256(f.read_bytes()).hexdigest() for f in fajly]
    baza = _baza()
    plosko0 = pst.plosko(baza)
    for r in _spisok()["sdvigi"] + _spisok()["stroki"]:
        pst.primenit(baza, r["pravki"])
    assert pst.plosko(baza) == plosko0 and [hashlib.sha256(f.read_bytes()).hexdigest() for f in fajly] == do
    assert (baza.S1[0].ves, baza.S2[0].ves) == (1.1, 1.23)                            # пара: S1 — BG11, S2 — BI03


def test_oshibki_spiska():
    with pytest.raises(ValueError, match="нет поля"):
        pst.zadat(_baza().S1[0].variant.S1, "razryv_otkr.net_takogo", 1)
    with pytest.raises(ValueError, match="равен null"):
        pst.zadat(_baza().S1[1].variant.S1, "razryv_otkr.okno", 1)               # у дневного члена блока разрыва нет
    with pytest.raises(ValueError, match="найден 0 раз"):
        pst.primenit(_baza(), [{"tip": "ves_x", "chlen": "XX99", "mnozhitel": 2}])
    assert re.fullmatch(r"[a-z0-9_]+", "ves_vse_p10")
