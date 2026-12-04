"""L7: путь `pozicii_tikera_A` → `_sobrat` на уровне позиций (S5 и S6), хвост 2026, защита дат и ставки.

Отбор параметров заменён заглушкой, которая возвращает для каждого запрошенного года `Z` массив позиций с меткой
`marker(стратегия, Z)`: по метке в строках позиций видно, из какого года отбора взяты позиции года Y.
Окно отбора V1 «до 1 января Y» в этих терминах — позиции года Y несут метку года Y−1. Сам отбор (граница окна,
комиссия) проверен рекордером в test_l7_otbory.py."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[2] / "scripts" / "diap"
sys.path[:0] = [str(_S), str(_S / "legacy_c22a4b3")]

import l3_proverka as pr  # noqa: E402
import l7_raschet as R  # noqa: E402
import l7_stavka as S  # noqa: E402
import l7_varianty as L  # noqa: E402

KOLONKI = ["variant", "strategy", "ticker", "test_year", "date", "position", "daily_gross_return"]


def _daily():
    dni = pd.bdate_range("2017-01-02", "2026-02-03")
    rng = np.random.default_rng(5)
    c = 100 * np.exp(np.cumsum(0.0005 + rng.normal(0, 0.012, len(dni))))
    sh = np.abs(rng.normal(0, 0.004, len(dni)))
    return pd.DataFrame({"ticker": "X", "date": dni, "open": c * (1 - sh / 2), "high": c * (1 + sh),
                         "low": c * (1 - sh), "close": c, "volume": 1e6 + rng.integers(0, 1000, len(dni))})


def marker(sid, god):
    return round({"S5": 0.1, "S6": 0.2}[sid] + 0.01 * (god - 2000), 6)


def marker_hvosta(sid, komissiya):
    return round({"S5": 0.5, "S6": 0.6}[sid] + komissiya, 6)


@pytest.fixture
def zagl(monkeypatch):
    vyzovy = {"otbor": [], "hvost": []}

    def zapusk(sid, d, years, komissiya):
        vyzovy["otbor"].append((sid, list(years), komissiya))
        return {y: np.full(d["n"], marker(sid, y)) for y in years}, {y: {"god": y} for y in years}

    def hvost(sid, d, komissiya):
        vyzovy["hvost"].append((sid, komissiya))
        return {2025: np.full(d["n"], marker_hvosta(sid, komissiya))}, {2025: {"hvost": komissiya}}

    monkeypatch.setattr(L, "zapusk_A", zapusk)
    monkeypatch.setattr(L, "zapusk_hvosta_2026", hvost)
    return vyzovy


def _proverit_okna(rows):
    """V0, V2: позиции года Y из отбора года Y; V1, V3: из отбора года Y−1 (окно до 1 января Y). S5 и S6."""
    df = pd.DataFrame(rows, columns=KOLONKI)
    for v, (sdvig, _) in L.VARIANTY.items():
        for sid, sname in L.STRAT:
            for g in L.GODA:
                x = df[(df["variant"] == v) & (df["strategy"] == sname) & (df["test_year"] == g)]["position"]
                assert len(x) > 200, (v, sid, g)
                assert set(x) == {marker(sid, g - sdvig)}, (v, sid, g, set(x))
    return df


def test_l7_pozicii_goda_Y_V1_V3_iz_otbora_do_1_yanvarya_Y_S5_i_S6(zagl):
    rows, prm = L.pozicii_tikera_A("X", _daily(), hvost=False)
    _proverit_okna(rows)
    assert {(s, tuple(y)) for s, y, k in zagl["otbor"] if k == 0.0040} == {
        ("S5", (2022, 2023, 2024, 2025)), ("S6", (2022, 2023, 2024, 2025)),
        ("S5", (2021, 2022, 2023, 2024)), ("S6", (2021, 2022, 2023, 2024))}
    assert len(prm) == 4 * 2 * 4 and {p[5] for p in prm} == {"ok"}


def test_l7_mutaciya_okno_vklyuchaet_god_Y_lovitsya_na_urovne_pozicij(zagl, monkeypatch):
    monkeypatch.setattr(L, "god_otbora", lambda god, sdvig: god)  # ошибка: окно V1 включает год Y
    rows, _ = L.pozicii_tikera_A("X", _daily(), hvost=False)
    with pytest.raises(AssertionError):
        _proverit_okna(rows)


def test_l7_hvost_2026_V1_ravno_V0_i_V3_ravno_V2(zagl):
    rows, prm = L.pozicii_tikera_A("X", _daily())
    df = pd.DataFrame(rows, columns=KOLONKI)
    h = df[df["test_year"] == 2026]
    for sid, sname in L.STRAT:
        poz = {v: h[(h["variant"] == v) & (h["strategy"] == sname)]["position"] for v in L.VARIANTY}
        assert all(len(p) > 15 for p in poz.values())
        assert set(poz["V1"]) == set(poz["V0"]) == {marker_hvosta(sid, 0.0040)}
        assert set(poz["V3"]) == set(poz["V2"]) == {marker_hvosta(sid, 0.0005)}
    assert len(zagl["hvost"]) == 4  # один счёт на пару: две комиссии × две стратегии, не восемь
    par = {(p[0], p[1]): p[4] for p in prm if p[3] == 2026}
    assert all(par[("V1", s)] == par[("V0", s)] and par[("V3", s)] == par[("V2", s)] != par[("V0", s)]
               for _, s in L.STRAT)


def test_l7_hvost_2026_V1_ravno_V0_v_gotovyh_pozicijah():
    f = pr.ROOT / "docs/plany/diap/vyhod/l7/pozicii_A_varianty.parquet"
    if not f.exists():
        pytest.skip("нет файла позиций")
    d = pd.read_parquet(f)
    d = d[d["test_year"] == 2026]
    for a, b in (("V1", "V0"), ("V3", "V2")):
        x = d[d["variant"] == a].set_index(["strategy", "ticker", "date"])["position"].sort_index()
        y = d[d["variant"] == b].set_index(["strategy", "ticker", "date"])["position"].sort_index()
        assert len(x) > 0 and x.equals(y), (a, b)


def test_l7_data_posle_03_02_2026_vo_vhode_otkaz(tmp_path, monkeypatch):
    pozdno = pd.DataFrame({"date": pd.to_datetime(["2026-02-03", "2026-02-04"]), "ticker": "X"})
    with pytest.raises(pr.OtkazVhoda):
        R.proverit_daty(pozdno, "тест")
    R.proverit_daty(pozdno.iloc[:1], "тест")  # ровно 03.02.2026 допустимо
    f = tmp_path / "ohlcv.parquet"
    pozdno.to_parquet(f)
    monkeypatch.setattr(pr, "OHLCV", f)
    with pytest.raises(pr.OtkazVhoda):
        R.chitat_ohlcv()


def test_l7_etalon_s_datoj_posle_03_02_2026_otkaz(tmp_path, monkeypatch):
    import l7_otbory as M
    f = tmp_path / "etalon.parquet"
    pd.DataFrame({"date": pd.to_datetime(["2026-02-05"]), "approach": "A", "test_year": 2026}).to_parquet(f)
    monkeypatch.setattr(M, "ETALON", f)
    with pytest.raises(pr.OtkazVhoda):
        M.sverit_s_etalonom(pd.DataFrame({"variant": ["V0"], "strategy": ["S5"], "ticker": ["X"], "test_year": [2026],
                                          "date": pd.to_datetime(["2026-02-03"])}))


def _fajl_stavki(tmp_path, nachalo, suffix, pozdno=False):
    dni = ["2022-01-01", "2024-01-01", "2026-01-12"] if nachalo else ["2025-06-01", "2026-01-12"]
    f = pd.DataFrame({"data_vstupleniya": pd.to_datetime(dni + (["2026-02-16"] if pozdno else [])),
                      "stavka_pct": ([10.0, 20.0, 16.0] if nachalo else [20.0, 16.0]) + ([15.5] if pozdno else [])})
    p = tmp_path / f"stavka{suffix}"
    f.to_parquet(p) if suffix == ".parquet" else f.to_csv(p, index=False)
    return p


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_l7_stavka_fajl_zamenyaet_ryad_na_vsem_periode(tmp_path, suffix):
    dni = pd.bdate_range("2022-01-03", "2026-02-03")
    r, pozdnie = S.stavka(_fajl_stavki(tmp_path, True, suffix, pozdno=True), dni)
    assert pozdnie == 1  # строка 16.02.2026 — справочник дат, не применяется
    assert r.loc["2022-06-01"] == 0.10 and r.loc["2024-06-03"] == 0.20 and r.loc["2026-02-03"] == 0.16
    assert r.index.max() == pd.Timestamp("2026-02-03")


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_l7_stavka_ne_pokryvayushchaya_period_otkaz(tmp_path, suffix):
    with pytest.raises(pr.OtkazVhoda, match="не покрывает"):
        S.stavka(_fajl_stavki(tmp_path, False, suffix), pd.bdate_range("2022-01-03", "2026-02-03"))


def test_l7_stavka_proekta_ne_pokryvaet_2022_2024():
    with pytest.raises(pr.OtkazVhoda):
        S.stavka(S.STAVKA_HVOST, pd.bdate_range("2022-01-03", "2026-02-03"))


def test_l7_stavka_po_umolchaniyu_osnovnoj_ryad_klyuchevaya_hvost_ne_nol():
    """Прежнее ожидание: ряд печати 21 % на 30.12.2025. Теперь по умолчанию — основной ряд (ключевая по датам вступления): 16 %;
    21 % остаётся только в справочном ряду диссертации (stavka_dis)."""
    dni = S.Y.load_rf_stored().index.union(pd.bdate_range("2025-12-31", "2026-02-03"))  # торговые дни расчёта
    r, pozdnie = S.stavka(None, dni)
    assert pozdnie == 0 and r.loc["2025-12-30"] == pytest.approx(0.16) and r.loc["2026-01-15"] == pytest.approx(0.16)
    assert r.loc["2022-02-15"] == pytest.approx(0.095) and r.loc["2022-03-01"] == pytest.approx(0.20)  # поправка первоисточника в основном ряду
    assert r.loc["2022-06-01"] != r.loc["2026-01-15"]
    assert r.loc["2026-02-03"] == pytest.approx(0.16) and not r.isna().any() and r.index.max() == pd.Timestamp("2026-02-03")


def test_l7_stavka_dis_ryad_dissertacii_do_30_12_2025_dalshe_osnovnoj():
    dni = S.Y.load_rf_stored().index.union(pd.bdate_range("2025-12-31", "2026-02-03"))
    r2, (r1, _) = S.stavka_dis(dni), S.stavka(None, dni)
    assert r2.loc["2025-12-30"] == pytest.approx(0.21) and r2.loc["2026-01-15"] == pytest.approx(0.16)
    assert r2.loc["2022-02-15"] == pytest.approx(0.085) and r1.loc["2022-02-15"] == pytest.approx(0.095)  # февраль 2022: ряд диссертации ≠ основной
