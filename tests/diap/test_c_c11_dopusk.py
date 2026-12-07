"""Ц13д (круг 11, ДОП4 разделы 6, 7, 9): допуск «без лучших 5 % сделок» (`c_stress`), исключение из правила корреляции для оконного S6
(`c_dvojniki`, ключ карточки `bez_korr`), строки отчёта (`c_otchet_dop`: без 5 % сделок, база сдвига кр.8 из `peresch.csv`).
Синтетика с известным ответом; ожидаемые числа считает тест, не код проекта. В сеть и к настоящим данным не ходит.
Мутации — monkeypatch внутри теста: мутант обязан ронять проверку (`pytest.raises(AssertionError)`); подложенные в исходник — в GATES_C13d.md."""
import csv
import json
import os
import sys
from math import ceil
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

sys.path.insert(0, os.environ.get("C_DIAP_SKRIPTY") or str(Path(__file__).resolve().parents[2] / "scripts/diap"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import c as C  # noqa: E402
import c_dvojniki as DJ  # noqa: E402
import c_otchet as OT  # noqa: E402
import c_otchet_dop as DOP  # noqa: E402
import c_pokazateli as PK  # noqa: E402
import c_progon as PR  # noqa: E402
import c_reestr as RE  # noqa: E402
import c_stress as ST  # noqa: E402
import c_variant as V  # noqa: E402
import test_c_c10_otchet as C10  # noqa: E402
import test_c_c10_stress as CS  # noqa: E402
import test_c_dvojniki as D  # noqa: E402
import test_c_otchet as TO  # noqa: E402
import test_c_progon as P  # noqa: E402
import test_c_stress as S  # noqa: E402

NOVYE = ("ss_bez_5pct", "dolya_bez_5pct", "ubrano_sdelok_5pct")


# ---------------------------------------------------------------- Т: k = max(1, round(0,05·N)), условие, столбцы

def _ozhidaemyj_bez(d, s, dolya):
    """Ручной ответ: из сделок с входом в окно берутся k лучших по `rezultat`, результат вычитается из `net` дня выхода бумаги."""
    k = max(1, round(dolya * len(s)))
    ozh = d.copy()
    for _, x in s.sort_values("rezultat", ascending=False).head(k).iterrows():
        ozh.loc[(ozh["ticker"] == x["ticker"]) & (ozh["den"] == x["vyhod"].normalize()), "net"] -= x["rezultat"]
    return ozh, k


def proverit_k5():
    for n, k in ((140, 7), (50, 2), (10, 1), (130, 6)):          # round(0,05·50) = round(2,5) = 2 (до чётного); ceil дал бы 3; N = 10 → max(1, 0)
        d, s = CS.dni_sdelki(n)
        assert ST.bez_luchshih_sdelok(d, s, CS.OKNO_2022["R"], ST.DOLYA_SDELOK_5)[1] == k, n


def test_k_pyati_procentov_n140_7_n50_2_minimum_odna():
    proverit_k5()


def test_mutaciya_ceil_u_5_procentov_lovitsya(monkeypatch):
    proverit_k5()
    real = ST.bez_luchshih_sdelok

    def s_ceil(dni, sdelki, okno, dolya=ST.DOLYA_SDELOK):          # мутант: k = ceil(dolya·N)
        n = len(ST.sdelki_v_okne(sdelki, okno))
        return real(dni, sdelki, okno, dolya=ceil(dolya * n) / n if n else dolya)[0], max(1, ceil(dolya * n))
    monkeypatch.setattr(ST, "bez_luchshih_sdelok", s_ceil)
    with pytest.raises(AssertionError):
        proverit_k5()


@pytest.mark.parametrize("n, k", [(70, 4), (30, 2), (90, 4)])
def test_bez_luchshih_sdelok_dolya_005_okruglenie_kak_v_python(n, k):
    """ДОП4 раздел 6: `round` — как в Python (до чётного). N = 70: 3,5 → 4 (int дал бы 3); N = 30: 1,5 → 2 (int дал бы 1);
    N = 90: 4,5 → 4 (ceil дал бы 5). Ожидания — из контракта, не из кода."""
    d, s = CS.dni_sdelki(n)
    d5, ubrano = ST.bez_luchshih_sdelok(d, s, CS.OKNO_2022["R"], dolya=0.05)
    assert ubrano == k
    ozh, k_ozh = _ozhidaemyj_bez(d, s, 0.05)
    assert k_ozh == k
    assert d5["net"].to_numpy() == pytest.approx(ozh["net"].to_numpy(), abs=1e-12)    # снято ровно k лучших, не больше и не меньше


def test_stress_obshchee_5pct_izvestnyj_otvet_i_nan_pri_sharpe_ne_polozhitelnom():
    d, s = CS.dni_sdelki(140)
    kr = CS.stavka_dnej("2021-11-01", "2023-01-31")
    z = ST.stress_obshchee({"dni": d, "sdelki": s}, kr, CS.BUM, CS.OKNO_2022, PK)
    ozh, k = _ozhidaemyj_bez(d, s, 0.05)
    sh5 = S.sharpe_ruchnoj(ozh, kr, CS.OKNO_2022["R"], 3)
    assert k == 7 and z["ubrano_sdelok_5pct"] == 7 and z["ubrano_sdelok"] == 1                       # 1 % — прежний столбец (k = 1)
    assert z["ss_bez_5pct"] == pytest.approx(sh5, rel=1e-12) and z["dolya_bez_5pct"] == pytest.approx(sh5 / z["sharpe_R"], rel=1e-12)
    assert abs(sh5 - z["ss_bez_1pct"]) > 1e-4                                                          # 5 % и 1 % — разные числа (тест их различает)
    minus = d.assign(net=-d["net"].abs() - 0.001)                                                       # Шарп R ≤ 0 → доли нет
    zm = ST.stress_obshchee({"dni": minus, "sdelki": s}, kr, CS.BUM, CS.OKNO_2022, PK)
    assert zm["sharpe_R"] <= 0 and zm["dolya_bez_5pct"] != zm["dolya_bez_5pct"]


def test_stolbcy_5pct_v_konce_kolonok_stress_i_v_uslovii_stress():
    assert tuple(ST.KOLONKI_STRESS[-3:]) == NOVYE and all(k in ST.KOLONKI for k in NOVYE) and ST.KOLONKI[-2:] == ["dopushchen_d9", "prichina"]
    assert all(k in ST.STRESS_KOLONKI for k in NOVYE)
    assert ST.proverit_stress([["dolya_bez_5pct", ">=", 0.5]]) == [["dolya_bez_5pct", ">=", 0.5]]
    assert ST.proverit_stress({"S6": [["ss_bez_5pct", ">", 0], ["ubrano_sdelok_5pct", ">=", 1]]})["S6"][1] == ["ubrano_sdelok_5pct", ">=", 1]
    with pytest.raises(ST.OtkazStress):
        ST.proverit_stress([["dolya_bez_7pct", ">=", 0.5]])
    assert ST._v_csv({"ubrano_sdelok_5pct": 7.0})["ubrano_sdelok_5pct"] == "7"                          # целое, не «7.000000»


def test_uslovie_dolya_bez_5pct_na_granice():
    z = {"dolya_bez_5pct": 0.5, "ss_bez_5pct": 0.4, "ubrano_sdelok_5pct": 7}
    assert ST.dopusk_stress(z, [["dolya_bez_5pct", ">=", 0.5]])[0] == 1
    assert ST.dopusk_stress(z, [["dolya_bez_5pct", ">", 0.5]])[0] == 0                                  # строго
    assert ST.dopusk_stress(dict(z, dolya_bez_5pct=0.4999), [["dolya_bez_5pct", ">=", 0.5]])[0] == 0
    assert ST.dopusk_stress(dict(z, dolya_bez_5pct=float("nan")), [["dolya_bez_5pct", ">=", -9]])[0] == 0
    assert ST.dopusk_stress(dict(z, dolya_bez_5pct=""), [["dolya_bez_5pct", ">=", -9]])[0] == 0


def test_karta_s_usloviem_5pct_schitaet_stolbcy_i_dopusk(tmp_path):
    stroki, _ = CS.schet(tmp_path, [["dolya_bez_5pct", ">=", -1e9], ["ubrano_sdelok_5pct", ">=", 1]], dopusk=[["R_sharpe_ew", ">", 0.5]])
    z = stroki[0]
    assert z["ubrano_sdelok_5pct"] == 10 and z["dopushchen_d9"] == 1                                    # sdelki_100(2): 200 сделок в R (2015–2021), k = 10
    assert z["ss_bez_5pct"] == pytest.approx(z["dolya_bez_5pct"] * z["sharpe_R"], rel=1e-12)
    stroga, _ = CS.schet(tmp_path / "s", [["ubrano_sdelok_5pct", ">=", 11]], dopusk=[["R_sharpe_ew", ">", 0.5]])
    assert all(s["dopushchen_d9"] == 0 and "ubrano_sdelok_5pct" in s["prichina"] for s in stroga)
    bez, _ = CS.schet(tmp_path / "b", None)                                                             # без `stress` новые столбцы пусты
    assert all(bez[0][k] == "" for k in NOVYE)


# ---------------------------------------------------------------- `--check` прежних файлов допуска (раздел 6)

def _staryj_fajl(stroki, put):
    """Файл прежнего кода: те же строки, но заголовок без трёх новых столбцов."""
    kol = [k for k in ST.KOLONKI if k not in NOVYE]
    with open(put, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, kol, lineterminator="\n")
        w.writeheader()
        w.writerows({k: ST._v_csv(s)[k] for k in kol} for s in stroki)
    return put


def _stroki_dlya_sverki(tmp_path):
    stroki, _ = CS.schet(tmp_path, [["sdelok_R", ">=", 1]], dopusk=[["R_sharpe_ew", ">", 0.5]])
    return stroki


def proverit_staryj_fajl(tmp_path):
    stroki = _stroki_dlya_sverki(tmp_path)
    put = _staryj_fajl(stroki, tmp_path / "dopusk_C10.csv")
    assert ST.sverit(stroki, put) == [] and ST.ne_sverennye(put) == list(NOVYE)                         # прежний файл сверяется по общим столбцам
    isporcheno = [dict(s, SS=s["SS"] + 1e-3) if i == 0 else s for i, s in enumerate(stroki)]
    assert any("SS" in p for p in ST.sverit(isporcheno, put))                                           # общий столбец расходится — видно
    return stroki, put


def test_sverka_prezhnego_fajla_po_obshchim_stolbcam_i_novye_nazvany(tmp_path):
    proverit_staryj_fajl(tmp_path)
    novyj = tmp_path / "novyj.csv"
    stroki = _stroki_dlya_sverki(tmp_path / "n")
    ST.zapisat(stroki, novyj)
    assert ST.sverit(stroki, novyj) == [] and ST.ne_sverennye(novyj) == []
    isporcheno = [dict(s, dolya_bez_5pct=s["dolya_bez_5pct"] + 0.01) if i == 0 else s for i, s in enumerate(stroki)]
    assert any("dolya_bez_5pct" in p for p in ST.sverit(isporcheno, novyj))                             # в новом файле новые столбцы сверяются
    lishnij = tmp_path / "lishnij.csv"
    ST.zapisat(stroki, lishnij)
    lishnij.write_text(lishnij.read_text(encoding="utf-8").replace("hash_originala", "hash_originala,drugoj", 1), encoding="utf-8")
    assert any("drugoj" in p for p in ST.sverit(stroki, lishnij))                                      # столбец файла, которого нет в коде, — расхождение


def test_mutaciya_sverka_po_vsem_kolonkam_lovitsya(monkeypatch, tmp_path):
    proverit_staryj_fajl(tmp_path / "a")
    monkeypatch.setattr(ST, "kolonki_faila", lambda put: list(ST.KOLONKI))                              # мутант: сверка по всем столбцам, как будто они есть
    with pytest.raises(AssertionError):
        proverit_staryj_fajl(tmp_path / "b")


def test_komanda_check_prezhnego_fajla_kod_0_i_govorit_chto_ne_sverila(tmp_path, monkeypatch, capsys):
    stroki, put = proverit_staryj_fajl(tmp_path)
    monkeypatch.setattr(ST, "vyschitat", lambda karta, sha=None, **kw: stroki)
    monkeypatch.setattr(ST, "put_dopuska", lambda karta, papka=None: put)
    assert ST.main(["C10", "--check"]) == 0
    vyvod = capsys.readouterr().out
    assert "пересчёт совпал с файлом" in vyvod and "не сверялось" in vyvod and all(k in vyvod for k in NOVYE)
    isporcheno = [dict(s, SS=s["SS"] + 1e-3) if i == 0 else s for i, s in enumerate(stroki)]
    monkeypatch.setattr(ST, "vyschitat", lambda karta, sha=None, **kw: isporcheno)
    assert ST.main(["C10", "--check"]) == 1
    assert "SS" in capsys.readouterr().out
    monkeypatch.setattr(ST, "ne_sverennye", lambda p: [])                                              # мутант: молчит о несверенном
    monkeypatch.setattr(ST, "vyschitat", lambda karta, sha=None, **kw: stroki)
    assert ST.main(["C10", "--check"]) == 0
    assert "не сверялось" not in capsys.readouterr().out


# ---------------------------------------------------------------- `para_bez_polya` для карточки C11 без правок

def _stroka_c11(tmp_path, monkeypatch, sh1, sh2, stress):
    """Карточка `C11` (S5, `stress` с условием на `dolya_bez_5pct`, `para_bez_polya`) — как в `test_c_c10_styki2.stroka_s5`, имя карточки другое."""
    papka, kart = tmp_path / "cel", tmp_path / "kart"
    para, s = S.op5(), S.op5(filtr_obem=2.0)
    S.v_reestr(papka, para, 1, kartochka="C11", r1=1.2, r2=1.2)
    S.v_reestr(papka, s, 2, kartochka="C11", r1=sh1, r2=sh2)
    kart.mkdir()
    k = {"v": 1, "kartochka": "C11", "krug": 11, "dopusk": [], "stress": stress,
         "varianty": [{"nomer": 1, "opisanie": para}, {"nomer": 2, "opisanie": s, "para_bez_polya": 1}]}
    (kart / "C11_varianty.json").write_text(json.dumps(k), encoding="utf-8")
    vse = ST.varianty_v_reestre(PR.chitat_kartochku("C11", kart), RE.chitat(papka), S.SHA, V)
    r, rez = S.rez_nochi(god=2017)
    okna = {"R": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-06")), "R1": (pd.Timestamp("2017-03-01"), pd.Timestamp("2017-03-03")),
            "R2": (pd.Timestamp("2017-03-04"), pd.Timestamp("2017-03-06"))}
    monkeypatch.setattr(ST, "stress_obshchee", lambda *a, **kw: {"sharpe_R": 1.0, "ss_bez_1pct": 0.8, "dolya_bez_1pct": 0.8, "ubrano_sdelok": 1, "sdelok_R": 150,
                                                                 "ss_bez_5pct": 0.6, "dolya_bez_5pct": 0.6, "ubrano_sdelok_5pct": 7})
    return ST._stroka(vse[1], {e["nomer_v_kartochke"]: e for e in vse}, {**r, "stavka": None}, SimpleNamespace(poschitat=lambda *a, **kw: rez), PK, okna,
                      ST.proverit_stress(stress))


@pytest.mark.parametrize("sh1, sh2, dop", [(1.3, 1.3, 1), (1.2, 1.3, 0), (1.3, 1.2, 0)])
def test_para_bez_polya_v_kartochke_c11_dejstvuet_pri_stress_5pct(tmp_path, monkeypatch, sh1, sh2, dop):
    z = _stroka_c11(tmp_path, monkeypatch, sh1, sh2, {"S5": [["dolya_bez_5pct", ">=", 0.6]]})
    assert z["para_bez_polya"] == 1 and (z["sharpe_pary_R1"], z["sharpe_pary_R2"]) == (1.2, 1.2) and z["dolya_bez_5pct"] == 0.6
    assert z["dopushchen_d9"] == dop and (dop == 1) == (z["prichina"] == "")                         # условие stress верно; решает пара: строго выше в R1 и R2
    z = _stroka_c11(tmp_path / "x", monkeypatch, sh1, sh2, {"S5": [["dolya_bez_5pct", ">", 0.6]]})   # граница строго: условие не выполнено
    assert z["dopushchen_d9"] == 0 and "dolya_bez_5pct" in z["prichina"]


# ---------------------------------------------------------------- правило корреляции с исключением (раздел 7)

OKONNOE = {"tf": "M10", "perenos": True, "derzhat_dnej": 1, "vremya_vyhoda": "10:00", "vyhod_okno": ["10:00", "10:30"], "okno_vhoda": ["10:30", "17:00"]}


def _karta_k(kd, imya, stroki, **dop):
    kd.mkdir(parents=True, exist_ok=True)
    k = {"v": 1, "kartochka": imya, "krug": 11, "dopusk": DJ.DOPUSK_DVOJNIKA,
         "varianty": [{"nomer": 1000 + i, "opisanie": json.loads(r["opisanie"])} for i, r in enumerate(stroki, 1)], **dop}
    (kd / f"{imya}_varianty.json").write_text(json.dumps(k), encoding="utf-8")


def _kand(tmp_path, spec, klyuch=DJ.BEZ_KORR, **kw):
    """spec — [(razmer, мера, стратегия, оконный?)]; карточка `C11d` (с ключом `bez_korr`, если `klyuch` не None). Ряды: 0,11 ≈ 0,15 (x); 0,12 ≈ 0,13 (y)."""
    D._ryady()
    kd, cel = tmp_path / "kart", tmp_path / "cel"
    stroki = [D._stroka_h(r, m, "C11d", s=s, **(OKONNOE if okno else {})) for r, m, s, okno in spec]
    _karta_k(kd, "C11d", stroki, **({} if klyuch is None else {"bez_korr": klyuch}))
    for r in stroki:
        RE.dopisat(r, cel)
    D.Dvizhok.schetchik = []
    return DJ.kandidaty(["C11d"], papka=cel, papka_kart=kd, **kw, **D.mody())


def _z(res, s, razmer):
    return next(z for z in res["stroki"][s] if z["nomer_v_kartochke"] == round(razmer * 100))


def test_okonnyj_s6_s_korrelyaciej_099_vzyat(tmp_path):
    res = _kand(tmp_path, [(0.11, 0.30, "S6", True), (0.15, 0.33, "S6", True)])
    z2 = _z(res, "S6", 0.15)
    assert z2["vzyat"] and z2["korr"] > 0.99 and z2["okno"]                                              # корреляция 0,99 с взятым оконным — всё равно взят
    assert "взят: выход окном, правило корр. не действует" in res["tekst"]
    assert _z(res, "S6", 0.11)["vzyat"] and _z(res, "S6", 0.11)["korr"] is None


def test_s6_bez_okna_s_korrelyaciej_k_okonnomu_ne_beretsya_a_okonnyj_beretsya(tmp_path):
    """Неоконный S6 (x-подобный) к оконному — нет; оконный (x-подобный) к неоконному взятому — да; неоконный y к оконному y — нет «включая оконные»."""
    res = _kand(tmp_path, [(0.11, 0.30, "S6", True), (0.15, 0.33, "S6", False), (0.12, 0.40, "S6", True), (0.13, 0.45, "S6", False)])
    assert _z(res, "S6", 0.11)["vzyat"] and not _z(res, "S6", 0.15)["vzyat"] and _z(res, "S6", 0.15)["korr"] > 0.99
    assert _z(res, "S6", 0.12)["vzyat"] and not _z(res, "S6", 0.13)["vzyat"] and "корреляция ≥ 0,9" in res["tekst"]
    res2 = _kand(tmp_path / "v", [(0.11, 0.30, "S6", False), (0.15, 0.33, "S6", True)])               # оконный после неоконного: правило не действует
    assert _z(res2, "S6", 0.15)["vzyat"] and _z(res2, "S6", 0.15)["korr"] > 0.99


def test_s5_s_vyhod_okno_pravilo_dejstvuet(tmp_path):
    res = _kand(tmp_path, [(0.11, 0.30, "S5", True), (0.15, 0.33, "S5", True)])
    assert _z(res, "S5", 0.11)["vzyat"] and not _z(res, "S5", 0.15)["vzyat"] and not _z(res, "S5", 0.15)["okno"]
    assert "взят: выход окном" not in res["tekst"]


def test_bez_klyucha_pravilo_prezhnee_dazhe_dlya_okonnogo_s6(tmp_path):
    res = _kand(tmp_path, [(0.11, 0.30, "S6", True), (0.15, 0.33, "S6", True)], klyuch=None)
    assert not _z(res, "S6", 0.15)["vzyat"] and not _z(res, "S6", 0.15)["okno"] and "взят: выход окном" not in res["tekst"]


def test_maks_na_strategiyu_dejstvuet_i_dlya_okonnyh(tmp_path):
    res = _kand(tmp_path, [(0.11, 0.30, "S6", True), (0.15, 0.33, "S6", True), (0.12, 0.35, "S6", True)], maks=2)
    assert [z["vzyat"] for z in res["stroki"]["S6"]] == [True, True, False] and res["stroki"]["S6"][2]["prichina"] == "лимит"


def test_chuzhoe_znachenie_klyucha_kod_2(tmp_path, capsys):
    for plohoe in ("S5_vyhod_okno", "", "S6", True, ["S6_vyhod_okno"]):
        with pytest.raises(DJ.DopuskOtkaz, match="bez_korr"):
            _kand(tmp_path / str(plohoe), [(0.11, 0.30, "S6", True)], klyuch=plohoe)
    with pytest.raises(DJ.DopuskOtkaz, match="bez_korr"):                                              # JSON null — тоже иное значение (ключ есть)
        DJ.proverit_bez_korr({"kartochka": "X", "bez_korr": None})
    D._ryady()
    kd, cel = tmp_path / "k2" / "kart", tmp_path / "k2" / "cel"
    r = D._stroka_h(0.11, 0.30, "C11d", s="S6", **OKONNOE)
    RE.dopisat(r, cel)
    _karta_k(kd, "C11d", [r], bez_korr="vse")
    assert C.main(["--kandidaty", "C11d"], papka=cel, papka_kart=kd, **D.mody()) == 2
    assert "отказ:" in capsys.readouterr().err
    assert DJ.proverit_bez_korr({"kartochka": "X"}) is None and DJ.proverit_bez_korr({"bez_korr": DJ.BEZ_KORR}) == DJ.BEZ_KORR


def test_okonnyj_tolko_s6_i_vyhod_okno_na_verhnem_urovne():
    verh = V.normalizovat({"strategiya": "S6", "tf": "M10", **{k: v for k, v in OKONNOE.items() if k != "tf"}})
    assert DJ.okonnyj(verh) and not DJ.okonnyj({**verh, "strategiya": "S5"}) and not DJ.okonnyj(V.normalizovat({"strategiya": "S6", "tf": "M10"}))
    vo_vtorom = {"strategiya": "S6", "vyhod_okno": None, "vtoroe": {"opisanie": {"vyhod_okno": ["10:00", "10:30"]}, "ves_pervogo": 0.5}}
    assert not DJ.okonnyj(vo_vtorom)                                                                  # `vyhod_okno` только во втором правиле — не оконный


def test_dvojniki_perenosit_klyuch_istochnika_na_kartochku_dvojnikov(tmp_path):
    kd = tmp_path / "kart"
    _karta_k(kd, "C7", [], bez_korr=DJ.BEZ_KORR, dopusk=[["R_vhodov", ">=", 200]], varianty=[{"nomer": 1, "opisanie": {"strategiya": "S5"}}])
    RE.dopisat(D._stroka_c7(3, 1.0), tmp_path / "cel")
    m = D.mody()
    m["dvizhok"], m["pokaz"] = D.DvizhokDvojnikov(), D.Lin(lambda x: abs(x - 0.37))
    k = DJ.dvojniki("C7", "C7d", papka=tmp_path / "cel", papka_kart=kd, **m)["kartochka"]
    assert k["bez_korr"] == DJ.BEZ_KORR and json.loads((kd / "C7d_varianty.json").read_text(encoding="utf-8"))["bez_korr"] == DJ.BEZ_KORR
    _karta_k(kd, "C8", [], bez_korr="vse", dopusk=[["R_vhodov", ">=", 200]], varianty=[{"nomer": 1, "opisanie": {"strategiya": "S5"}}])
    with pytest.raises(DJ.DopuskOtkaz):                                                               # чужое значение в источнике — отказ до счёта
        DJ.dvojniki("C8", "C8d", papka=tmp_path / "cel", papka_kart=kd, **m)
    assert not (kd / "C8d_varianty.json").exists()
    _karta_k(kd, "C9", [], dopusk=[["R_vhodov", ">=", 200]], varianty=[{"nomer": 1, "opisanie": {"strategiya": "S5"}}])
    RE.dopisat(dict(D._stroka_c7(3, 1.0), kartochka="C9"), tmp_path / "cel")
    assert "bez_korr" not in DJ.dvojniki("C9", "C9d", papka=tmp_path / "cel", papka_kart=kd, **m)["kartochka"]   # без ключа — не появляется


@pytest.mark.parametrize("mutant", ["vse_s6", "bez_klyucha", "vse_strategii"])
def test_mutacii_isklyucheniya_lovyatsya(tmp_path, monkeypatch, mutant):
    """Мутант: исключение для всех S6 (окно не нужно); исключение без ключа карточки; исключение для любой стратегии с окном (S5 тоже)."""
    def proverka(papka):
        a = _kand(papka / "a", [(0.11, 0.30, "S6", True), (0.15, 0.33, "S6", False)])               # неоконный к оконному — нет
        b = _kand(papka / "b", [(0.11, 0.30, "S6", True), (0.15, 0.33, "S6", True)], klyuch=None)    # ключа нет — правило прежнее
        c = _kand(papka / "c", [(0.11, 0.30, "S5", True), (0.15, 0.33, "S5", True)])                # S5 — правило действует
        assert not _z(a, "S6", 0.15)["vzyat"] and not _z(b, "S6", 0.15)["vzyat"] and not _z(c, "S5", 0.15)["vzyat"]
    proverka(tmp_path / "ok")
    if mutant == "vse_s6":
        monkeypatch.setattr(DJ, "okonnyj", lambda op: op.get("strategiya") == "S6")
    elif mutant == "vse_strategii":
        monkeypatch.setattr(DJ, "okonnyj", lambda op: bool(op.get("vyhod_okno")))
    else:
        monkeypatch.setattr(DJ, "_hashi_okonnyh", lambda kartochki, papka_kart, variant: {
            variant.hash_opisaniya(variant.normalizovat(v["opisanie"])) for im in kartochki for v in PR.chitat_kartochku(im, papka_kart)["varianty"]
            if DJ.okonnyj(variant.normalizovat(v["opisanie"]))})
    with pytest.raises(AssertionError):
        proverka(tmp_path / "mut")


# ---------------------------------------------------------------- строки отчёта (раздел 9)

OKNO_V = P.OKNA["V"]


def _nachalo():
    d, s = CS.dni_sdelki(130)                                          # k5 = round(6,5) = 6 (до чётного); ceil дал бы 7; 1 % — k = 1
    kr = CS.stavka_dnej("2021-11-01", "2026-03-01", 0.08)
    return d, s, kr


def test_otchet_stroki_bez_5pct_izvestnyj_otvet_chislo_snyatyh_i_poryadok():
    d, s, kr = _nachalo()
    ozh, k = _ozhidaemyj_bez(d, s, 0.05)
    sh5 = S.sharpe_ruchnoj(ozh, kr, OKNO_V, 3)
    reestr, vorota = C10.dve_pary()
    t = C10.tab(reestr, vorota, chitat_dni=lambda n: (d, kr), chitat_sdelki=lambda n: s)
    assert k == 6 and C10.yach("Шарп без 5% сд.", *[OT._s(sh5)] * 4) in t and C10.yach("Снято сд. (5%)", "6", "6", "6", "6") in t
    i = t.index(C10.yach("Снято сделок", "1", "1", "1", "1"))
    assert t[i + 1] == C10.yach("Шарп без 5% сд.", *[OT._s(sh5)] * 4) and t[i + 2].startswith("Снято сд. (5%)")      # сразу после строк 1 %
    assert abs(sh5 - S.sharpe_ruchnoj(_ozhidaemyj_bez(d, s, 0.01)[0], kr, OKNO_V, 3)) > 1e-4
    assert max(len(x) for x in t) <= 60
    t0 = C10.tab(reestr, vorota, chitat_dni=lambda n: (d, kr))                                         # сделок нет — тире, не ноль
    assert C10.yach("Снято сд. (5%)", "—", "—", "—", "—") in t0 and C10.yach("Шарп без 5% сд.", "—", "—", "—", "—") in t0


def test_mutaciya_5pct_cherez_odin_procent_lovitsya(monkeypatch):
    test_otchet_stroki_bez_5pct_izvestnyj_otvet_chislo_snyatyh_i_poryadok()
    real = DOP._bez_1pct
    monkeypatch.setattr(DOP, "_bez_1pct", lambda dni_stavka, sdelki, okno, dolya=ST.DOLYA_SDELOK: real(dni_stavka, sdelki, okno))   # мутант: доля игнорируется
    with pytest.raises(AssertionError):
        test_otchet_stroki_bez_5pct_izvestnyj_otvet_chislo_snyatyh_i_poryadok()


def test_stroki_5pct_ne_dlinnee_60_znakov_i_mutaciya_61_lovitsya(monkeypatch):
    d, s, kr = _nachalo()
    reestr, vorota = C10.dve_pary()
    for metka in ("Шарп без 5% сд.", "Снято сд. (5%)"):
        assert len(metka) <= OT.W0
    assert max(len(x) for x in C10.tab(reestr, vorota, chitat_dni=lambda n: (d, kr), chitat_sdelki=lambda n: s)) <= 60
    monkeypatch.setattr(OT, "W0", 17)                                                                  # мутант: метка шире столбца → строка 61 знак
    with pytest.raises(ValueError, match="61"):
        C10.tab(reestr, vorota, chitat_dni=lambda n: (d, kr), chitat_sdelki=lambda n: s)


UST = [{"strategiya": "S5", "hash_bazy": "b" * 16, "parametr": "vremya_vyhoda", "V_sharpe_ew": "0.3"},
       {"strategiya": "S5", "hash_bazy": "b" * 16, "parametr": "vyhod_okno", "V_sharpe_ew": "0.5"}]
PERESCH = [dict(C10.vor(2, 1, "S5", "b" * 16 + "@abcd1234", C10.pok(0.25, 1.0, -2.0, 50.0, n=1000)), nomer_otkrytiya_bazy="1")]
ZAG_SDVIG = "Сдвиг выхода ± бар: мин … макс (Шарп V)"
POYASNENIE = "  кр.8: база и соседи — с дивидендами (просмотр)"


def proverit_sdvig_s_peresch():
    reestr, vorota = C10.dve_pary()
    t = C10.tab(reestr, vorota, ustoj_stroki=UST, peresch=PERESCH)
    i = t.index(ZAG_SDVIG)
    assert t[i + 1:i + 7] == ["  S5 кр.8 (база с див. 0,25): 0,30 … 0,50",                          # база — Шарп V строки peresch.csv (0,25), не открытия (0,32)
                              "  S6 кр.8 (база 1,03): не считалось —", "    соседи считались только для пар отбора; прежний код",
                              "  S5 отб. (база 0,40): не запускалось", "  S6 отб. (база 1,20): не запускалось", POYASNENIE]
    assert all(len(x) <= 60 for x in t)


def test_sdvig_kr8_baza_iz_peresch_i_poyasnenie_pod_blokom():
    proverit_sdvig_s_peresch()


def test_sdvig_kr8_dva_pravila_zagolovok_s_bazoj_iz_peresch():
    reestr, vorota = C10.dve_pary()
    ust = UST + [{"strategiya": "S5", "hash_bazy": "b" * 16, "parametr": "vtoroe.vremya_vyhoda", "V_sharpe_ew": "-0.1"}]
    t = C10.tab(reestr, vorota, ustoj_stroki=ust, peresch=PERESCH)
    i = t.index(ZAG_SDVIG)
    assert t[i + 1:i + 4] == ["  S5 кр.8 (база с див. 0,25):", "    выход ночного правила: 0,30 … 0,50", "    выход второго правила: -0,10 … -0,10"]


def test_sdvig_kr8_bez_peresch_ili_bez_sosedej_prezhnij_tekst():
    reestr, vorota = C10.dve_pary()
    t = C10.tab(reestr, vorota, ustoj_stroki=UST)                                                      # строки пересчёта нет: прежний вид, пояснения нет
    i = t.index(ZAG_SDVIG)
    assert t[i + 1] == "  S5 кр.8 (база 0,32): 0,30 … 0,50" and POYASNENIE not in t
    t2 = C10.tab(reestr, vorota, peresch=PERESCH)                                                      # пересчёт есть, соседей нет: «не считалось»
    i = t2.index(ZAG_SDVIG)
    assert t2[i + 1] == "  S5 кр.8 (база 0,32): не считалось —" and POYASNENIE not in t2
    assert not any("с див." in x for x in t2[i:])


def test_sdvig_otbor_ne_menyaetsya_peresch_ne_trogaet_otbor():
    reestr, vorota = C10.dve_pary()
    ust = UST + [{"strategiya": "S5", "hash_bazy": "d" * 16, "parametr": "vremya_vyhoda", "V_sharpe_ew": "0.2"}]
    per = PERESCH + [dict(C10.vor(4, 17, "S5", "d" * 16 + "@abcd1234", C10.pok(0.9, 1.0, -2.0, 50.0, n=1000)), nomer_otkrytiya_bazy="17")]
    t = C10.tab(reestr, vorota, ustoj_stroki=ust, peresch=per)
    assert "  S5 отб. (база 0,40): 0,20 … 0,20" in t                                                  # база отбора — открытие (0,40), не peresch (0,90)


def test_mutaciya_baza_sdviga_iz_otkrytiya_lovitsya(monkeypatch):
    proverit_sdvig_s_peresch()
    monkeypatch.setattr(DOP, "_baza_s_div", lambda k, v, po_peresch, bd: None)                         # мутант: база кр.8 — Шарп открытия
    with pytest.raises(AssertionError):
        proverit_sdvig_s_peresch()


def test_mutaciya_otchet_ne_peredaet_peresch_lovitsya(monkeypatch):
    proverit_sdvig_s_peresch()
    real = DOP.stroki_c10
    monkeypatch.setattr(DOP, "stroki_c10", lambda pary, dannye, dni, sd, ust, peresch=None, bd=None: real(pary, dannye, dni, sd, ust))   # мутант
    with pytest.raises(AssertionError):
        proverit_sdvig_s_peresch()


def test_fajl_otcheta_est_stroki_5pct_i_shirina_60(tmp_path):
    P.zapolnit(tmp_path)
    assert C.main(["--otchet"], papka=tmp_path, dannye=P.Dannye(), pokaz=P.Pokaz()) == 0
    tekst = (tmp_path / "otchet.md").read_text(encoding="utf-8")
    assert "Шарп без 5% сд." in tekst and "Снято сд. (5%)" in tekst and max(len(x) for x in tekst.split("\n")) <= 60
