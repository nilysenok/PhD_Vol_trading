"""Ц15а (правки по оценке круга 11): счёт просмотров, `c_stress --check`, таблица открытий после круга 8, легенда и размер позиции, одно
определение DSR (`c_otchet.dsr_okna`). Синтетика с известным ответом; ожидания считает тест. Каталог кода — `C_DIAP_SKRIPTY` (мутации в копии,
приставка `c15_`). В сеть и к настоящим данным не ходит."""
import csv
import json
import math
import os
import re
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c_otchet as OT  # noqa: E402
import c_otchet_tab as TB  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import test_c_c11_dopusk as TD  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_otchet_dop as TOD  # noqa: E402
import test_c_progon as P  # noqa: E402

lines, tekushchij = TOD.lines, TOD.tekushchij


# ---------------------------------------------------------------- п. 1: счёт просмотров

def _papka_prosmotrov(tmp_path):
    """Три файла: разработка S5 (2 строки), разработка S6 (3), записи разборов проверки (7 строк) — шаблон `prosmotry_*.csv` берёт все три."""
    for imya, n in (("prosmotry_c9_S5.csv", 2), ("prosmotry_c9_S6.csv", 3), ("prosmotry_proverki.csv", 7)):
        (tmp_path / imya).write_text("a\n" + "1\n" * n, encoding="utf-8")
    return tmp_path


def test_vsego_prosmotrov_eto_s5_plyus_s6_a_fajl_proverki_ne_vhodit(tmp_path):
    """Было «всего» = сумма всех значений словаря (2 + 3 + 7 = 12); стало S5 + S6 = 5; семь записей разборов — только в своей строке."""
    prosm = RE.chitat_prosmotry(_papka_prosmotrov(tmp_path))
    assert prosm["S5"] == 2 and prosm["S6"] == 3
    reestr, vorota = TOD.pary()
    t = lines(TO.tablica(tekushchij(reestr), vorota, prosmotry=prosm, prosmotry_proverki=7))
    assert "Просмотров вне реестра: S5 2, S6 3 (всего 5)" in t and "  записей разборов: 7" in t
    assert not any("всего 12" in s for s in t)
    assert "  S5: этап «Ц» 2; до этапа «Ц» 62; просмотры 2 = 66" in t       # N разработки — тоже без файла проверки


# ---------------------------------------------------------------- п. 2: c_stress --check

def _fajl_bez(stroki, put, bez):
    kol = [k for k in ST.KOLONKI if k not in bez]
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, kol, lineterminator="\n")
        w.writeheader()
        w.writerows({k: ST._v_csv(s)[k] for k in kol} for s in stroki)
    return put


def test_check_propusk_stolbcov_tolko_dlya_treh_stolbcov_5_procentov(tmp_path):
    stroki = TD._stroki_dlya_sverki(tmp_path / "s")
    assert ST.sverit(stroki, _fajl_bez(stroki, tmp_path / "ok.csv", ST.MOZHNO_NE_SVERYAT)) == []             # три столбца 5 % — можно
    assert ST.ne_sverennye(tmp_path / "ok.csv") == list(TD.NOVYE) and set(ST.MOZHNO_NE_SVERYAT) == set(TD.NOVYE)
    for k in ST.KOLONKI:
        if k in ST.MOZHNO_NE_SVERYAT or k == "hash_originala":                       # ключ строк: без него сверять нечем (отказ иным путём)
            continue
        put = _fajl_bez(stroki, tmp_path / f"bez_{k}.csv", {k})
        assert any(k in p for p in ST.sverit(stroki, put)), k                         # любой другой столбец — расхождение
        assert ST.ne_sverennye(put) == [], k                                          # и «не сверялось» о нём не врёт


def test_check_myutaciya_analitika_skryt_dopushchen_d9_i_perevernut_reshenie(tmp_path, monkeypatch, capsys):
    """Файл без `dopushchen_d9` и `prichina`, решение пересчёта перевёрнуто: код 1 (прежде код 0 — сверка шла по общим столбцам)."""
    stroki = TD._stroki_dlya_sverki(tmp_path / "s")
    put = _fajl_bez(stroki, tmp_path / "dopusk_C11.csv", {"dopushchen_d9", "prichina"})
    perevernuto = [dict(s, dopushchen_d9=1 - int(s["dopushchen_d9"]), prichina="") for s in stroki]
    assert any("dopushchen_d9" in p for p in ST.sverit(perevernuto, put)) and any("prichina" in p for p in ST.sverit(stroki, put))
    monkeypatch.setattr(ST, "vyschitat", lambda karta, sha=None, **kw: perevernuto)
    monkeypatch.setattr(ST, "put_dopuska", lambda karta, papka=None: put)
    assert ST.main(["C11", "--check"]) == 1 and "dopushchen_d9" in capsys.readouterr().out


# ---------------------------------------------------------------- п. 3, 4: таблица открытий, легенда, размер позиции

def _s5_s6_otbor():
    """S5: № 1 (открытие 1, кр.8), № 2 (открытие 9, отбор); S6: № 3 (открытие 2, кр.8), № 4 (открытие 10, отбор) — разный `razmer` в описании."""
    reestr = [TO.reestr_stroka(1, "S5", "a" * 16, TO.S5R), TO.reestr_stroka(2, "S5", "b" * 16, TO.S5R),
              TO.reestr_stroka(3, "S6", "c" * 16, TO.S6R), TO.reestr_stroka(4, "S6", "d" * 16, TO.S6R)]
    for r, razmer in zip(reestr, (0.41, 1.0, 0.33, 0.9)):
        r["opisanie"] = json.dumps({"strategiya": r["strategiya"], "razmer": razmer})
    vorota = [TO.vorota_stroka(1, 1, "S5", "a" * 16, TO.S5V), TO.vorota_stroka(3, 2, "S6", "c" * 16, TO.S6V),
              TO.vorota_stroka(2, 9, "S5", "b" * 16, TO.S5V), TO.vorota_stroka(4, 10, "S6", "d" * 16, TO.S6V)]
    return tekushchij(reestr), vorota


def test_tablica_otkrytij_posle_kruga_8_s_chislami():
    reestr, vorota = _s5_s6_otbor()
    t = lines(TO.tablica(reestr, vorota))
    i = t.index("После просмотра проверки (открытие > 8):")
    zag = "откр. стр. ст.  Шарп р→п    дох.,%  прос.,%  мера,%"
    assert t[i + 1] == zag and t[i + 4] == "все — отбор, не проверка вне выборки"
    # Шарп разработки — строка реестра открытия (0,64 у S5, 2,06 у S6), проверки — vorota (0,32; 1,03); дох., прос., мера — проверка
    assert t[i + 2].split() == ["9", "2", "S5", "0,64→0,32", "1,8", "-1,9", "75,0"]
    assert t[i + 3].split() == ["10", "4", "S6", "2,06→1,03", "3,7", "-4,7", "50,0"]
    kon = lambda s: [m.end() for m in re.finditer(r"\S+", s)]  # noqa: E731
    for stroka in (t[i + 2], t[i + 3]):
        assert kon(stroka)[-3:] == kon(zag)[-3:] and stroka[15] == " " and stroka[16] != " " and len(stroka) <= 60   # колонки под заголовком
    assert not [s for s in lines(TO.tablica(reestr, vorota[:2])) if s.startswith("После просмотра")]    # нет открытий с № 9 — нет таблицы


def test_legenda_prosadka_sharp_i_bez_5_procentov_stroki_do_60():
    reestr, vorota = _s5_s6_otbor()
    t = lines(TO.tablica(reestr, vorota))
    shapka = t[:t.index("")]
    for chast in ("Просадка — средняя из просадок 17 бумаг", "Шарп зависит от размера позиции: свободные деньги",
                  "  получают ставку; размер выбран по мере на разработке", "Без 5 % сд.: убраны 5 % сделок с лучшим результатом"):
        assert chast in shapka, chast
    assert shapka[:8] == TB.legenda() and max(len(s) for s in shapka) <= 60


def test_razmer_pozicii_chetyreh_stolbcov_pod_glavnoj_tablicej():
    reestr, vorota = _s5_s6_otbor()
    t = lines(TO.tablica(reestr, vorota))
    i = next(j for j, s in enumerate(t) if s.startswith("Мера, %"))              # первая «Мера, %» — последняя строка главной таблицы (проверка)
    assert t[i + 1] == "Размер позиции: 0,41; 0,33; 1,00; 0,90"                # порядок столбцов: S5 кр.8 (№ 1), S6 кр.8 (№ 3), S5 отб. (№ 2), S6 отб. (№ 4)
    t2 = lines(TO.tablica(*TOD.pary()))                                      # без `razmer` в описании и без отбора — тире, не выдумка
    assert "Размер позиции: —; —; —; —" in t2


# ---------------------------------------------------------------- п. 5: одно определение DSR

def test_dsr_okna_odno_opredelenie_dlya_otchyota_i_paketa():
    reestr, vorota = TOD.dve_otkrytyh_s5()
    tekushchij(reestr)
    d, pk = TO.dannye_otchet(), P.Pokaz()
    v0 = vorota[0]                                                           # S5: открыты № 2 (Шарп 0,5) и № 1 (0,2) — разброс по ним, соседи — только в N
    for dop in (0, 10):
        dsr, n = OT.dsr_okna("V", reestr, vorota, "S5", v0, d, pk, dop=dop)
        assert n == 2 + dop and dsr == pytest.approx(TOD.dsr_prov(2 + dop), rel=1e-12)
    dsr, n = OT.dsr_okna("V", reestr, vorota, "S5", v0, d, pk, dop=10, n=211)
    assert n == 211 and dsr == pytest.approx(TOD.dsr_prov(211), rel=1e-12)  # N всех попыток: явный
    r = next(x for x in reestr if x["nomer"] == "2")
    dsr, n = OT.dsr_okna("R", reestr, vorota, "S5", r, d, pk, dop=145)
    assert n == 2 + 62 + 145 and dsr == pytest.approx(TOD.dsr_razr(0.8, 209), rel=1e-12)
    assert math.isnan(OT.dsr_okna("V", reestr, vorota, "S5", None, d, pk)[0])
    # одно открытие при N > 1 — DSR не определён, при N = 1 — разброс 0
    s6 = [v for v in vorota if v["strategiya"] == "S6"]
    assert math.isnan(OT.dsr_okna("V", reestr, vorota, "S6", s6[0], d, pk, dop=3)[0]) and not math.isnan(OT.dsr_okna("V", reestr, vorota, "S6", s6[0], d, pk)[0])


def test_tablica_dsr_chitaet_tu_zhe_funkciyu():
    reestr, vorota = TOD.dve_otkrytyh_s5()
    tekushchij(reestr)
    d, pk = TO.dannye_otchet(), P.Pokaz()
    t = lines(TO.tablica(reestr, vorota, prosmotry={"S5": 145, "S6": 261, "prochie": 0}, ustoj={"S5": 10, "S6": 0}))
    assert TO.kletki(t, "DSR пров. N откр")[0] == OT._s(OT.dsr_okna("V", reestr, vorota, "S5", vorota[0], d, pk, dop=10)[0])
    assert TO.kletki(t, "DSR разр.")[0] == OT._s(OT.dsr_okna("R", reestr, vorota, "S5", reestr[1], d, pk, dop=145)[0])
    assert TO.kletki(t, "N откр.+соседи")[0] == str(OT.dsr_okna("V", reestr, vorota, "S5", vorota[0], d, pk, dop=10)[1])
