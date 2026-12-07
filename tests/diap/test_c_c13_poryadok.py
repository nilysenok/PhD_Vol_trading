"""Ц18в (круг 13, ДОП6 раздел 3): `c.py --kandidaty … --dopusk … --poryadok god_min` — кандидаты по убыванию `sh_god_min` оригинала; N с просмотрами c13.
Синтетика с известным ответом (ряды и меры — как в `test_c_dvojniki`: № 11 = x, № 12 = y, № 14 = z независимы; № 15 ≈ x). Каталог кода — `C_DIAP_SKRIPTY`.
В сеть и к настоящим данным не ходит (просмотры c13 читаются как файлы счётчика строк)."""
import math
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_dvojniki as DJ  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_reestr as RE  # noqa: E402
import test_c_c12_otchet as T12  # noqa: E402
import test_c_dvojniki as D  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_otchet_dop as TOD  # noqa: E402

KOLONKI = "hash_originala,strategiya,dopushchen_d9,sh_god_min"
ORIG = D._original


def _fajl(tmp_path, znacheniya, kolonki=KOLONKI, d9=1):
    """Файл допуска: {top_n оригинала: sh_god_min (строка или число)} для S5."""
    return D._dopusk_csv(tmp_path / "d9.csv", [(ORIG(top_n=t), "S5", d9, g) for t, g in znacheniya.items()], kolonki=kolonki)


def _pul(tmp_path, spec):
    """spec — [(razmer, мера, top_n)]; карточка `C7d`, S5; возвращает (каталог карточек, каталог реестра)."""
    D._ryady()
    tmp_path.mkdir(parents=True, exist_ok=True)
    kd, cel = tmp_path / "kart", tmp_path / "cel"
    stroki = [D._stroka_h(r, m, "C7d", top_n=t) for r, m, t in spec]
    D._karta(kd, "C7d", stroki)
    for r in stroki:
        RE.dopisat(r, cel)
    return kd, cel


def _nomera(res, s="S5"):
    return [z["nomer_v_kartochke"] for z in res["stroki"][s]]


def _vzyato(res, s="S5"):
    return [z["nomer_v_kartochke"] for z in res["stroki"][s] if z["vzyat"]]


def _kand(tmp_path, spec, znacheniya, poryadok="god_min", **kw):
    kd, cel = _pul(tmp_path, spec)
    return DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=_fajl(tmp_path, znacheniya), poryadok=poryadok, **kw, **D.mody())


TRI = [(0.11, 0.30, 1), (0.12, 0.31, 2), (0.14, 0.32, 3)]      # меры растут с номером; x, y, z независимы
GOD_MIN = {1: "0.5", 2: "1.5", 3: "1.0"}                       # убывание sh_god_min: № 12, № 14, № 11


def proverit_poryadok(tmp_path):
    res = _kand(tmp_path / "g", TRI, GOD_MIN)
    assert _nomera(res) == [12, 14, 11] and _vzyato(res) == [12, 14, 11]
    assert [z["god_min"] for z in res["stroki"]["S5"]] == [1.5, 1.0, 0.5]
    assert _vzyato(_kand(tmp_path / "g1", TRI, GOD_MIN, maks=1)) == [12]                                  # --maks 1 берёт лучший год-мин…
    res_m = _kand(tmp_path / "m", TRI, GOD_MIN, poryadok=None, maks=1)                                      # …а не лучшую меру
    assert _nomera(res_m) == [11, 12, 14] and _vzyato(res_m) == [11]


def test_poryadok_god_min_otlichaetsya_ot_mery_i_maks_1_beret_raznyh(tmp_path):
    proverit_poryadok(tmp_path)


def test_dvojnik_ishchetsya_po_hashu_originala_a_hashi_ne_putayutsya(tmp_path):
    """Файл допуска знает только оригинал (описание без `razmer`): два двойника одного оригинала (размеры 0,11 и 0,12) получают одно значение."""
    res = _kand(tmp_path, [(0.11, 0.30, 1), (0.12, 0.31, 1), (0.14, 0.32, 3)], {1: "2.0", 3: "1.0"})
    assert _nomera(res) == [11, 12, 14] and [z["god_min"] for z in res["stroki"]["S5"]] == [2.0, 2.0, 1.0]
    assert all(z["hash"] != ORIG(top_n=1) for z in res["stroki"]["S5"])                                    # у двойника свой хэш, в файле — оригинала


def test_ravenstvo_god_min_po_mere_zatem_po_sharpu_i_nomeru(tmp_path):
    res = _kand(tmp_path, [(0.11, 0.30, 1), (0.12, 0.31, 2), (0.14, 0.29, 3)], {1: "0.5", 2: "1.0", 3: "1.0"})
    assert _nomera(res) == [14, 12, 11]                                                                    # равный год-мин: меньшая мера (№ 14: 0,29) первой
    res2 = _kand(tmp_path / "w", [(0.11, 0.30, 1), (0.12, 0.31, 2), (0.14, 0.32, 3)], {1: "1.0", 2: "1.0", 3: "1.0"})
    assert _nomera(res2) == [11, 12, 14]                                                                   # все равны — прежний порядок по мере
    assert math.isclose(res2["stroki"]["S5"][0]["god_min"], 1.0)


def test_pravilo_korrelyacii_dejstvuet_v_novom_poryadke(tmp_path):
    """№ 15 ≈ № 11 (корр. > 0,99): по `god_min` первым идёт № 15 и блокирует № 11; по мере первым шёл бы № 11 и блокировал № 15."""
    spec = [(0.11, 0.30, 1), (0.15, 0.33, 2), (0.12, 0.35, 3)]
    res = _kand(tmp_path / "g", spec, {1: "1.0", 2: "2.0", 3: "0.5"})
    z = {z["nomer_v_kartochke"]: z for z in res["stroki"]["S5"]}
    assert _nomera(res) == [15, 11, 12] and _vzyato(res) == [15, 12]
    assert not z[11]["vzyat"] and z[11]["korr"] > 0.99 and "корреляция ≥ 0,9" in z[11]["prichina"]
    assert _vzyato(_kand(tmp_path / "m", spec, {1: "1.0", 2: "2.0", 3: "0.5"}, poryadok=None)) == [11, 12]


def test_tri_otkaza_kod_2(tmp_path, capsys):
    kd, cel = _pul(tmp_path, TRI)
    horoshij = _fajl(tmp_path, GOD_MIN)
    argv = ["--kandidaty", "C7d", "--poryadok", "god_min"]
    with pytest.raises(DJ.DopuskOtkaz, match="--dopusk"):
        DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, poryadok="god_min", **D.mody())
    assert C.main(argv, papka=cel, papka_kart=kd, **D.mody()) == 2 and "отказ:" in capsys.readouterr().err
    bez = D._dopusk_csv(tmp_path / "bez.csv", [(ORIG(top_n=1), "S5", 1)], kolonki="hash_originala,strategiya,dopushchen_d9")
    with pytest.raises(DJ.DopuskOtkaz, match="sh_god_min"):
        DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=bez, poryadok="god_min", **D.mody())
    assert C.main(argv + ["--dopusk", str(bez)], papka=cel, papka_kart=kd, **D.mody()) == 2 and "sh_god_min" in capsys.readouterr().err
    for plohoe in ("", "  ", "abc", "nan", "inf"):                                                        # пусто или не число у кандидата пула
        f = _fajl(tmp_path, {1: "0.5", 2: plohoe, 3: "1.0"})
        with pytest.raises(DJ.DopuskOtkaz, match="sh_god_min"):
            DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f, poryadok="god_min", **D.mody())
        assert C.main(argv + ["--dopusk", str(f)], papka=cel, papka_kart=kd, **D.mody()) == 2 and "отказ:" in capsys.readouterr().err
    horoshij = _fajl(tmp_path, GOD_MIN)                                                                     # (файл переписан в цикле — пишем заново)
    assert C.main(argv + ["--dopusk", str(horoshij)], papka=cel, papka_kart=kd, **D.mody()) == 0
    with pytest.raises(SystemExit) as e:                                                                    # иное значение — отказ argparse (код 2)
        C.main(["--kandidaty", "C7d", "--poryadok", "mera", "--dopusk", str(horoshij)], papka=cel, papka_kart=kd, **D.mody())
    assert e.value.code == 2


def test_pustoe_znachenie_ne_u_kandidata_pula_ne_otkaz(tmp_path):
    """Пустое значение у оригинала вне допуска (`dopushchen_d9 = 0`) или вне карточки — не кандидат пула, отказа нет."""
    kd, cel = _pul(tmp_path, TRI)
    f = D._dopusk_csv(tmp_path / "d9.csv", [(ORIG(top_n=1), "S5", 1, "0.5"), (ORIG(top_n=2), "S5", 0, ""), (ORIG(top_n=3), "S5", 1, "1.0"),
                                           (ORIG(top_n=9), "S5", 1, "")], kolonki=KOLONKI)
    res = DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f, poryadok="god_min", **D.mody())
    assert _nomera(res) == [14, 11]


def test_pechat_vtoraya_stroka_stolbec_god_min_i_bez_parametra_tekst_prezhnij(tmp_path):
    spec = [(0.11, 0.30, 1), (0.12, 0.31, 2), (0.14, 0.32, 3)]
    zn = {1: "2.0", 2: "1.5", 3: "0.123"}                                                                  # порядок по мере и по год-мин совпадает
    kd, cel = _pul(tmp_path, spec)
    f = _fajl(tmp_path, zn)
    s = DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f, poryadok="god_min", **D.mody())["tekst"].split("\n")
    b = DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f, **D.mody())
    assert s[1] == f"Порядок: по убыванию наименьшего годового Шарпа разработки оригинала (sh_god_min, файл {f}); равенство — по мере"
    assert "год мин" in s[4] and s[4].index("Шарп R") < s[4].index("год мин") < s[4].index("макс. корр.")
    assert [x[54:62] for x in s if x[:9].strip().isdigit()][:3] == ["  2,000 ", "  1,500 ", "  0,123 "]    # три знака после «Шарп R»
    ubrat = [x[:54] + x[62:] if (x[:9].strip().isdigit() or "№ реестра" in x) else x for x in s]
    assert "\n".join(ubrat[:1] + ubrat[2:]) == b["tekst"]                                                    # без второй строки и столбца — прежний текст
    assert "Порядок" not in b["tekst"] and "год мин" not in b["tekst"] and "god_min" not in b["stroki"]["S5"][0]
    zagolovok = f"{'№ реестра':>9} {'№ карт.':>7} {'hash':<16} {'R_мера, %':>10} {'Шарп R':>7} {'макс. корр.':>11}  взят"
    assert zagolovok in b["tekst"].split("\n")                                                               # байт в байт, как до круга 13
    f_bez = D._dopusk_csv(tmp_path / "bez_gm.csv", [(ORIG(top_n=t), "S5", 1) for t in (1, 2, 3)], kolonki="hash_originala,strategiya,dopushchen_d9")
    assert DJ.kandidaty(["C7d"], papka=cel, papka_kart=kd, dopusk=f_bez, **D.mody())["tekst"].replace(str(f_bez), str(f)) == b["tekst"]   # столбец не нужен без параметра


# ---------------------------------------------------------------- мутации (подложены монкипатчем; тест обязан падать)

def test_mutaciya_poryadok_po_mere_vmesto_god_min_lovitsya(tmp_path, monkeypatch):
    proverit_poryadok(tmp_path / "a")
    ist = DJ._poryadok
    monkeypatch.setattr(DJ, "_poryadok", lambda stroki, god_min=None: ist(stroki))
    with pytest.raises(AssertionError):
        proverit_poryadok(tmp_path / "b")


def test_mutaciya_po_vozrastaniyu_lovitsya(tmp_path, monkeypatch):
    ist = DJ._poryadok
    monkeypatch.setattr(DJ, "_poryadok", lambda stroki, god_min=None: ist(stroki, {k: -v for k, v in god_min.items()}))
    with pytest.raises(AssertionError):
        proverit_poryadok(tmp_path)


def test_mutaciya_god_min_dvojnika_po_ego_hashu_lovitsya(tmp_path, monkeypatch):
    monkeypatch.setattr(DJ, "_hash_originala", lambda r, variant: r["hash"])
    with pytest.raises((AssertionError, KeyError)):
        proverit_poryadok(tmp_path)


def test_mutaciya_pustoe_znachenie_v_konec_bez_otkaza_lovitsya(tmp_path, monkeypatch, capsys):
    def v_konec(kand, s, znacheniya, variant):
        return {r["nomer"]: (RE.chislo(znacheniya[(s, DJ._hash_originala(r, variant))]) if znacheniya[(s, DJ._hash_originala(r, variant))].strip() else -math.inf)
                for r in kand}
    monkeypatch.setattr(DJ, "_god_min_pula", v_konec)
    with pytest.raises((AssertionError, pytest.fail.Exception)):                                           # «DID NOT RAISE» — это Failed
        test_tri_otkaza_kod_2(tmp_path, capsys)


# ---------------------------------------------------------------- N: просмотры c13 — в N разработки, открытия — в N проверки

def _prosmotry_c13(papka):
    papka.mkdir(parents=True, exist_ok=True)
    for imya, n in (("prosmotry_c13_S5.csv", 568), ("prosmotry_c13_S6.csv", 1088), ("prosmotry_c12_S5.csv", 4)):
        (papka / imya).write_text("a\n" + "1\n" * n, encoding="utf-8")
    return RE.chitat_prosmotry(papka)


def proverit_n_razrabotki(tmp_path):
    prosm = _prosmotry_c13(tmp_path)
    assert prosm["S5"] == 568 + 4 and prosm["S6"] == 1088
    reestr, vorota = TOD.pary()
    d = TO.dannye_otchet()
    s5, s6 = RE.popytki(reestr, "S5") + d.PREZHNIE_POPYTKI["S5"], RE.popytki(reestr, "S6") + d.PREZHNIE_POPYTKI["S6"]
    assert OT.chislo_razr(reestr, "S5", d, prosm) == s5 + 572 and OT.chislo_razr(reestr, "S6", d, prosm) == s6 + 1088
    assert OT.chislo_razr(reestr, "S5", d, prosm) - OT.chislo_razr(reestr, "S5", d, {"S5": 4, "S6": 0}) == 568     # ровно строки prosmotry_c13_S5.csv
    t = TOD.lines(TO.tablica(TOD.tekushchij(reestr), vorota, prosmotry=prosm))
    assert TO.kletki(t, "N разр.=попыток")[:2] == [str(s5 + 572), str(s6 + 1088)]


def test_n_razrabotki_rastet_na_chislo_strok_prosmotry_c13(tmp_path):
    proverit_n_razrabotki(tmp_path)


def test_n_nastoyashchih_fajlov_c13_vhodit_v_chitat_prosmotry():
    """Настоящие `cel/prosmotry_c13_<S>.csv` (счётчик строк, содержимое не используется): N растёт ровно на их строки (568 и 1 088 по ДОП6)."""
    s5, s6 = (len(RE.chitat_csv(RE.CEL / f"prosmotry_c13_{s}.csv")) for s in ("S5", "S6"))
    assert (s5, s6) == (568, 1088)
    prosm = RE.chitat_prosmotry(RE.CEL)
    ostal = {s: sum(len(RE.chitat_csv(f)) for f in sorted(RE.CEL.glob(f"prosmotry_*_{s}.csv")) if "c13" not in f.name) for s in ("S5", "S6")}
    assert prosm["S5"] == ostal["S5"] + s5 and prosm["S6"] == ostal["S6"] + s6


def test_mutaciya_n_bez_prosmotrov_c13_lovitsya(tmp_path, monkeypatch):
    proverit_n_razrabotki(tmp_path / "a")
    ist = RE.chitat_prosmotry

    def bez_c13(papka=RE.CEL):
        itog = ist(papka)
        for s in ("S5", "S6"):
            itog[s] -= len(RE.chitat_csv(Path(papka) / f"prosmotry_c13_{s}.csv"))
        return itog

    monkeypatch.setattr(RE, "chitat_prosmotry", bez_c13)
    with pytest.raises(AssertionError):
        proverit_n_razrabotki(tmp_path / "b")


def test_kazhdoe_otkrytie_v_n_proverki():
    reestr, vorota = TOD.dve_otkrytyh_s5()
    assert OT.chislo_prov(reestr, vorota, "S5") == 2 and OT.chislo_prov(reestr, vorota[:2], "S5") == 1
    assert OT.chislo_prov(reestr, vorota, "S6") == 1 and OT.chislo_prov(reestr, vorota[:1], "S6") == 0
    assert T12 is not None
