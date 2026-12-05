"""G6: команда круга детерминирована; таблицы KRUG_N*.csv — столбцы, число строк, согласие с расчётом. Показатели по барам и дням — известные ответы.
На синтетике (всегда) и на разработке K12 (если есть `out/pravila/razrabotka/bars_1d.parquet`): два запуска — побайтно одинаковые файлы."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, mera, pokazateli, pokazateli_schet as ps, variant

KOREN = Path(__file__).resolve().parents[1]
RAZR = KOREN / "moex_volatility" / "kontr" / "out" / "pravila" / "razrabotka" / "bars_1d.parquet"
BAZA = {"vhod": {"okno": 20, "porog": 1.5}, "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "max_bar": 10, "stop_atr": 1.5, "cel_atr": 3.0}}


def zapisat_kartochki(kat, karta=0):
    kat.mkdir(parents=True, exist_ok=True)
    v1 = {"id": "p1", "opisanie": "проба 1", "S1": BAZA, "S2": {**BAZA, "vyhod": {**BAZA["vyhod"], "srednyaya": {"tip": "peresechenie"}}}}
    v2 = {"id": "p2", "S1": {**BAZA, "napravleniya": "dlinnye"}, "S2": {**BAZA, "vhod": {"okno": 20, "porog": 1.5, "razvorot": True}}}
    for v in (v1, v2):
        (kat / f"{v['id']}.json").write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    (kat / f"KARTOCHKA_{karta}.json").write_text(json.dumps({"karta": karta, "varianty": ["p1", "p2"], "popytka_nachalo": 7}), encoding="utf-8")


def test_krug_determinirovan_i_tablicy(tmp_path):
    kat = tmp_path / "varianty"
    zapisat_kartochki(kat)
    ist = S.istochnik_1d(1300, 9)
    out1, out2 = tmp_path / "o1", tmp_path / "o2"
    for out in (out1, out2):
        krug.schitat_kartochku(0, kat, out, ist=ist, stavka_fn=S.stavka_const, log=lambda *_: None)
    for f in ("KRUG_0.csv", "KRUG_0_gody.csv", "KRUG_0_tikery.csv"):
        assert (out1 / f).read_bytes() == (out2 / f).read_bytes(), f
    t = pd.read_csv(out1 / "KRUG_0.csv")
    assert list(t.columns) == krug.kolonki_kruga() and len(t) == 4                      # 2 варианта × 2 исполнения
    assert list(t["variant"]) == ["p1", "p1", "p2", "p2"] and list(t["ispolnenie"]) == ["zakrytie_t", "otkrytie_t1"] * 2
    assert list(t["popytka"]) == [7, 8, 9, 10]
    assert (t["period_pokazatelej"] == "27.03.2015-30.12.2021").all()
    assert len(pd.read_csv(out1 / "KRUG_0_tikery.csv")) == 4 * 2 * 17
    g = pd.read_csv(out1 / "KRUG_0_gody.csv")
    assert set(g["strategiya"]) == {"S1", "S2"} and set(g["god"]) <= set(range(2015, 2022))
    # согласованность строки таблицы с расчётом мерой
    r = ps.schitat_variant(ist, variant.zagruzit(kat / "p1.json"), ps.RAZRABOTKA, S.stavka_const)
    s = t.iloc[0]
    o, m, pl, malo = mera.ocenka(r[0].S1.shest, r[0].S2.shest, len(r[0].S1.sdelki), len(r[0].S2.sdelki))
    assert s["mera"] == pytest.approx(m, rel=1e-8) and s["planka"] == pl and bool(s["malo_sdelok"]) == malo
    assert s["S1_sharpe_izbytochnyj"] == pytest.approx(r[0].S1.shest["sharpe_izbytochnyj"], rel=1e-8)
    assert s["korrelyaciya"] == pytest.approx(r[0].korr, rel=1e-8)


def test_krug_otkazy(tmp_path):
    kat = tmp_path / "v"
    kat.mkdir()
    with pytest.raises(FileNotFoundError):
        krug.schitat_kartochku(3, kat, tmp_path / "o", ist=S.istochnik_1d(300), stavka_fn=S.stavka_const)
    (kat / "KARTOCHKA_3.json").write_text(json.dumps({"karta": 4, "varianty": ["a"]}), encoding="utf-8")
    with pytest.raises(ValueError):
        krug.schitat_kartochku(3, kat, tmp_path / "o", ist=S.istochnik_1d(300), stavka_fn=S.stavka_const)


@pytest.mark.skipif(not RAZR.exists(), reason="нет данных разработки K12")
def test_krug_razrabotka_determinirovan(tmp_path):
    """G6 на настоящей разработке: пробный вариант на дневных барах, два запуска командой модуля — побайтно тот же результат."""
    kat = tmp_path / "varianty"
    zapisat_kartochki(kat)
    for out in ("a", "b"):
        assert krug.main(["--karta", "0", "--out", str(tmp_path / out), "--varianty", str(kat)]) == 0
    for f in ("KRUG_0.csv", "KRUG_0_gody.csv", "KRUG_0_tikery.csv"):
        assert (tmp_path / "a" / f).read_bytes() == (tmp_path / "b" / f).read_bytes(), f
    t = pd.read_csv(tmp_path / "a" / "KRUG_0.csv")
    assert len(t) == 4 and t["sdelok_vsego_S1"].min() > 0


# --- показатели по барам ----------------------------------------------------------------------------------------------------------

def test_dnevnoj_vnutridnevnye_bary_summa_i_ekspoziciya():
    """Два дня по три бара: net дня — сумма net баров; позиция дня — средняя |позиция| по барам; день в позиции — позиция на конец или net != 0."""
    t = pd.DatetimeIndex(["2020-01-06 10:00", "2020-01-06 11:00", "2020-01-06 12:00", "2020-01-07 10:00", "2020-01-07 11:00", "2020-01-07 12:00"])
    t_ns = t.values.astype("datetime64[ns]").astype(np.int64)
    pos = np.array([0, 1, 1, 1, 0, 0], float)
    gross = np.array([0.0, 0.0, 0.01, -0.02, 0.0, 0.0])
    kom = np.array([0.0, 0.001, 0.0, 0.0, 0.001, 0.0])
    r = pokazateli.dnevnoj(t_ns, pos, gross, kom, 0, 6)
    assert list(r["dni"].astype(str)) == ["2020-01-06", "2020-01-07"]
    assert np.allclose(r["net"], [0.01 - 0.001, -0.02 - 0.001])
    assert np.allclose(r["poz"], [2 / 3, 1 / 3]) and np.allclose(r["q"], r["poz"])
    # ночной разрыв принадлежит дню реализации: доход бара 10:00 второго дня (он содержит разрыв) — в день 2
    assert r["net"][1] < 0


def test_den_v_pozicii_po_net_bez_pozicii_na_konec():
    """Вход и стоп внутри одного бара: позиции на конец нет, но net != 0 → день «в позиции» (q = EPS), экспозиция не искажается."""
    t_ns = pd.DatetimeIndex(["2020-01-06 10:00", "2020-01-07 10:00"]).values.astype("datetime64[ns]").astype(np.int64)
    r = pokazateli.dnevnoj(t_ns, np.zeros(2), np.array([0.0, -0.01]), np.array([0.0, 0.001]), 0, 2)
    assert r["q"][1] == pokazateli.EPS_POZ and r["poz"][1] == 0.0 and r["q"][0] == 0.0


def test_sdelki_itogi_i_shest_na_nulevyh_dnyah():
    sd = np.array([[1, 1, 0.02, 0.001], [5, -1, -0.01, 0.001]])
    assert pokazateli.sdelki_itogi(sd) == (2, pytest.approx(0.5), pytest.approx(0.4))
    assert pokazateli.sdelki_itogi(np.zeros((0, 4))) == (0, 0.0, 0.0)
