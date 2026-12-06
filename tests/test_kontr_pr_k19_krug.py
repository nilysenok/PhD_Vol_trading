"""K19, G1: парное определение круга (`KARTOCHKA_N.json`: `"opredelenie": "s_dividendami"`). Синтетика во временных каталогах, сеть и настоящие данные не нужны.
Основное = расчёт варианта с `dividendy = true`, справочное = с `false`; без ключа файлы и поведение прежние (побайтно)."""
import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, para, pokazateli_schet as ps, signaly, variant

BAZA = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10, "stop_atr": 1.5, "cel_atr": 3.0}}
N = 1300
TRI = ["KRUG_0.csv", "KRUG_0_gody.csv", "KRUG_0_tikery.csv"]
NOVYE = ["KRUG_0_bezdiv.csv", "KRUG_0_bezdiv_gody.csv", "KRUG_0_bezdiv_tikery.csv", "KRUG_0_poloviny.csv", "KRUG_0_bezdiv_poloviny.csv", "KRUG_0_momenty.csv"]


def kartochki(kat, opredelenie=None, dividendy=None):
    kat.mkdir(parents=True, exist_ok=True)
    v1 = {"id": "p1", "S1": BAZA, "S2": {**BAZA, "vyhod": {**BAZA["vyhod"], "srednyaya": {"tip": "peresechenie"}}}}
    v2 = {"id": "p2", "S1": {**BAZA, "napravleniya": "dlinnye"}, "S2": {**BAZA, "vhod": {"okno": 20, "porog": 1.5, "razvorot": True}}}
    for v in (v1, v2):
        if dividendy is not None:
            v["dividendy"] = dividendy
        (kat / f"{v['id']}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    kart = {"karta": 0, "varianty": ["p1", "p2"], "popytka_nachalo": 7}
    if opredelenie:
        kart["opredelenie"] = opredelenie
    (kat / "KARTOCHKA_0.json").write_text(json.dumps(kart), encoding="utf-8")


def sobytiya():
    """Дивиденд 3 руб. (≈3 % цены) раз в 25 баров у каждой бумаги на барах 2015–2018 (дата — последний день с дивидендом)."""
    daty = pd.bdate_range("2014-06-02", periods=N)
    return {t: [(np.datetime64(daty[i], "D"), 3.0) for i in range(300, 1200, 25)] for t in variant.BUMAGI}


def istochnik():
    b = S.bary_1d(N, 9)
    return signaly.Istochnik(lambda tf: b, lambda tf: S.indeks_1d(N), sobytiya())


def schitat(tmp_path, nazvanie, opredelenie=None, dividendy=None):
    kat = tmp_path / f"var_{nazvanie}"
    kartochki(kat, opredelenie, dividendy)
    out = tmp_path / nazvanie
    krug.schitat_kartochku(0, kat, out, ist=istochnik(), stavka_fn=S.stavka_const, log=lambda *_: None)
    return out, kat


def etalon(tmp_path, kat, dividendy):
    """Прежний расчёт (без ключа) тех же карточек с заданным `dividendy` в JSON: эталон основного и справочного определения."""
    for p in kat.glob("p*.json"):
        d = json.loads(p.read_text(encoding="utf-8"))
        d["dividendy"] = dividendy
        p.write_text(json.dumps(d), encoding="utf-8")
    kart = json.loads((kat / "KARTOCHKA_0.json").read_text(encoding="utf-8"))
    kart.pop("opredelenie", None)
    (kat / "KARTOCHKA_0.json").write_text(json.dumps(kart), encoding="utf-8")
    out = tmp_path / f"etalon_{dividendy}"
    krug.schitat_kartochku(0, kat, out, ist=istochnik(), stavka_fn=S.stavka_const, log=lambda *_: None)
    return out


def test_bez_klyucha_fajly_prezhnie_i_net_novyh(tmp_path):
    out, _ = schitat(tmp_path, "a")
    assert sorted(p.name for p in out.iterdir()) == sorted(TRI)


def test_para_osnovnoe_i_spravochnoe_ravny_prezhnemu_raschetu(tmp_path):
    out, kat = schitat(tmp_path, "para", para.OPREDELENIE, dividendy=False)       # значение dividendy в JSON не важно
    assert sorted(p.name for p in out.iterdir()) == sorted(TRI + NOVYE)
    s = etalon(tmp_path, kat, True)
    b = etalon(tmp_path, kat, False)
    for f in TRI:
        assert (out / f).read_bytes() == (s / f).read_bytes(), f
        assert (out / f.replace("KRUG_0", "KRUG_0_bezdiv")).read_bytes() == (b / f).read_bytes(), f
    t, tb = pd.read_csv(out / "KRUG_0.csv"), pd.read_csv(out / "KRUG_0_bezdiv.csv")
    assert list(t["popytka"]) == list(tb["popytka"]) == [7, 8, 9, 10]
    assert (t["S1_sharpe_izbytochnyj"] != tb["S1_sharpe_izbytochnyj"]).all()      # дивиденды в выборке действительно меняют результат
    assert not (t["hesh_varianta"] == tb["hesh_varianta"]).any()                 # разные определения — разные хэши описания


def test_mutant_spravochnoe_s_dividendami_pojman(tmp_path, monkeypatch):
    out, kat = schitat(tmp_path, "chest", para.OPREDELENIE)
    b = etalon(tmp_path, kat, False)

    def sovpadaet(o):
        return all((o / f.replace("KRUG_0", "KRUG_0_bezdiv")).read_bytes() == (b / f).read_bytes() for f in TRI)
    assert sovpadaet(out)

    def mutant(ist, v, per, stavka_fn, es=(0, 1)):
        osn = dataclasses.replace(v, dividendy=True)
        r = ps.schitat_variant(ist, osn, per, stavka_fn, es=es)
        return (osn, r), (osn, r)                                                # «справочное» тоже с дивидендами
    monkeypatch.setattr(para, "schitat_paru", mutant)
    out2, _ = schitat(tmp_path, "mutant", para.OPREDELENIE)
    assert not sovpadaet(out2)


def test_momenty_znanyj_otvet(tmp_path):
    out, kat = schitat(tmp_path, "mom", para.OPREDELENIE)
    m = pd.read_csv(out / "KRUG_0_momenty.csv")
    assert list(m.columns) == para.KOLONKI_MOMENTOV and len(m) == 2 * 2 * 2 * 2
    assert set(m["opredelenie"]) == {"s_dividendami", "bez_dividendov"}
    v = dataclasses.replace(variant.zagruzit(kat / "p1.json"), dividendy=True)
    rez = ps.schitat_variant(istochnik(), v, ps.RAZRABOTKA, S.stavka_const)
    x = rez[1].S2.port["excess_ret"].values
    d = x - x.mean()
    s = m[(m["variant"] == "p1") & (m["ispolnenie"] == "otkrytie_t1") & (m["strategiya"] == "S2") & (m["opredelenie"] == "s_dividendami")].iloc[0]
    assert s["dnej"] == len(x) and s["srednee"] == pytest.approx(x.mean(), rel=1e-9) and s["std"] == pytest.approx(x.std(ddof=1), rel=1e-9)
    assert s["asimmetriya"] == pytest.approx(np.mean(d ** 3) / np.mean(d ** 2) ** 1.5, rel=1e-8)
    assert s["ekscess"] == pytest.approx(np.mean(d ** 4) / np.mean(d ** 2) ** 2, rel=1e-8)             # не избыточный: нормальное = 3
    assert s["sharpe_dnevnoj"] * np.sqrt(252) == pytest.approx(rez[1].S2.shest["sharpe_izbytochnyj"], rel=1e-9)
    assert s["sharpe_dnevnoj"] == pytest.approx(x.mean() / rez[1].S2.port["total_ret"].std(ddof=1), rel=1e-9)


def test_poloviny_znanyj_otvet_i_format(tmp_path):
    out, kat = schitat(tmp_path, "pol", para.OPREDELENIE)
    p = pd.read_csv(out / "KRUG_0_poloviny.csv")
    assert list(p.columns) == para.KOLONKI_POLOVIN and len(p) == 2 * 2 * 2 * 3 and set(p["tip"]) == {"polovina", "kontrol"}
    assert set(p["period"]) == {"p1_2015-03-27_2018-12-28", "p2_2019-01-03_2021-12-30", "polnyj"}
    v = dataclasses.replace(variant.zagruzit(kat / "p2.json"), dividendy=True)
    port = ps.schitat_variant(istochnik(), v, ps.RAZRABOTKA, S.stavka_const)[0].S1.port
    for imya, maska in (("p1_2015-03-27_2018-12-28", port.index <= "2018-12-28"), ("p2_2019-01-03_2021-12-30", port.index >= "2019-01-03"), ("polnyj", port.index >= "2000-01-01")):
        z = port[maska]
        sh = z["excess_ret"].mean() * np.sqrt(252) / z["total_ret"].std(ddof=1)
        r = p[(p["variant"] == "p2") & (p["ispolnenie"] == "zakrytie_t") & (p["strategiya"] == "S1") & (p["period"] == imya)].iloc[0]
        assert r["dnej"] == len(z) and r["sharpe_izbytochnyj"] == pytest.approx(sh, abs=6e-7)
    k = pd.read_csv(out / "KRUG_0.csv")
    pol = p[(p["period"] == "polnyj") & (p["strategiya"] == "S1")].set_index(["variant", "ispolnenie"])["sharpe_izbytochnyj"]
    for _, r in k.iterrows():
        assert pol[(r["variant"], r["ispolnenie"])] == pytest.approx(r["S1_sharpe_izbytochnyj"], abs=1e-6)       # контроль: «polnyj» = таблица круга


def test_poloviny_otbor_po_proshlomu_nachinayutsya_2017():
    idx = pd.bdate_range("2017-01-03", "2021-12-30")
    x = np.cos(np.arange(len(idx))) * 1e-3
    port = pd.DataFrame({"excess_ret": x, "total_ret": x, "trading_ret": x, "ekspoziciya": 0.1}, index=idx)
    rs = SimpleNamespace(port=port)
    rez = {0: SimpleNamespace(period="01.01.2017-30.12.2021", S1=rs, S2=rs)}
    p = para.poloviny("X", rez)
    assert {r["period"] for r in p} == {"p1_2017-01-01_2018-12-28", "p2_2019-01-03_2021-12-30", "polnyj"}


def test_neizvestnoe_znachenie_klyucha_oshibka(tmp_path):
    kat = tmp_path / "v"
    kartochki(kat, "bez_dividendov")
    with pytest.raises(ValueError, match="opredelenie"):
        krug.schitat_kartochku(0, kat, tmp_path / "o", ist=istochnik(), stavka_fn=S.stavka_const, log=lambda *_: None)
    assert not (tmp_path / "o").exists()
