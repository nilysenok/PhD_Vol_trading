"""K65: пакет пары на синтетике — просмотры до чтения, повтор побайтно, отказ при расхождении с открытыми числами, «без бумаги» = среднее остальных, вес ×1,1, резка дат, реестры не пишутся; мутанты.
Только синтетика во временных каталогах; открытый период, файлы ворот и `out/pravila/vorota/` не читаются."""
import numpy as np
import pandas as pd
import pytest

import kontr_pr_k65 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf as d, para_paket as pa, para_paket_schet as psc, para_paket_stroki as pst, pokazateli, vorota_ustoj as vu, vorota_ustoj_schet as sc

POLYA = ["variant", "vid", "chto", "vremya", "sha_koda", "sha_dannyh"]
CHTENIJ = 3 + 1 + 15 + 5 + 1                      # три бумаги мира, бутстрап, 15 сдвигов, 5 строк Б, основная пара


@pytest.fixture(scope="module")
def progon(tmp_path_factory):
    log = []
    k, baza = K.kuhnya(tmp_path_factory.mktemp("p65"), log)
    res = pa.zapusk("BG11", "BI03", **k)
    return k, baza, log, res


def _bajty(kat):
    return {p.name: p.read_bytes() for p in sorted(kat.iterdir()) if p.is_file()}


def test_prosmotry_do_chteniya(progon):
    k, _, log, _ = progon
    pr = pd.read_csv(k["prosmotry"])
    assert list(pr.columns) == POLYA and len(pr) == 2 * CHTENIJ
    assert log[0] == 2 and set(log[1:]) == {2 * CHTENIJ}                  # основная пара: только para_gody; все остальные чтения — когда реестр записан целиком
    assert pr["vid"].value_counts().to_dict() == {"para_bez_bumagi": 6, "para_butstrap": 2, "para_sdvig": 30, "para_stroka": 10, "para_gody": 2}
    assert set(pr["variant"]) == {"BG11", "BI03"} and set(pr["sha_dannyh"]) == {"dd0"} and set(pr["sha_koda"]) == {"kk1"}
    assert set(pr[pr.vid == "para_stroka"]["chto"]) == {"vesa_sborki_1", "vse_vesa_1", "bez_rezhima", "vhod_pozzhe", "bez_dividendov"}


def proverit_do_chteniya(tmp_path):
    k, _ = K.kuhnya(tmp_path)
    log = []
    k["schitat"] = lambda v: log.append(len(pd.read_csv(k["prosmotry"])) if k["prosmotry"].exists() else 0) or K.schitat65(v)
    pa.zapusk("BG11", "BI03", **k)
    assert log[0] == 2, "реестр просмотров не записан до чтения"


def test_reestr_do_chteniya_proveren(tmp_path):
    proverit_do_chteniya(tmp_path)


def test_mutant_prosmotr_posle_chteniya(tmp_path, monkeypatch):
    """Подложенная ошибка: запись просмотров заменена пустой (запись «после»), — проверка «до чтения» обязана упасть."""
    monkeypatch.setattr(vu, "zapisat_prosmotry", lambda *a, **kw: 0)
    with pytest.raises(AssertionError, match="до чтения"):
        proverit_do_chteniya(tmp_path)


def test_povtor_bez_novyh_strok_pobajtno(progon, tmp_path):
    k, _, _, _ = progon
    do = _bajty(k["out"])
    pa.zapusk("BG11", "BI03", **k)
    assert _bajty(k["out"]) == do and len(pd.read_csv(k["prosmotry"])) == 2 * CHTENIJ


def test_vyhody_i_reestry_ne_pishutsya(progon):
    k, _, _, res = progon
    imena = set(_bajty(k["out"]))
    vyhody = {f"PARA_BG11_BI03_{s}.csv" for s in ("paket_bez_bumagi", "paket_butstrap", "paket_sdvig", "paket_stroki", "paket_gody", "ryady", "sdelki")}
    assert vyhody <= imena
    assert imena - vyhody == {"SVOD_OTKRYTIJ.csv", "VOROTA_STAVKA.csv", "VOROTA_BG11.csv", "VOROTA_BI03.csv", "PARA_BG11_BI03_korr_2226.csv", "PARA_BG11_BI03.csv",
                              "PARA_PAKET_stroki.json", "VOROTA_REESTR.csv", "PROSMOTRY.csv"}       # никаких VOROTA_REESTR / SVOD_OTKRYTIJ / счётчиков кругов в выходах
    assert (k["out"] / "VOROTA_REESTR.csv").read_text(encoding="utf-8").count("\n") == 3 and len(pd.read_csv(k["out"] / "SVOD_OTKRYTIJ.csv")) == 2
    assert not (k["out"] / "varianty").exists() or sorted(p.name for p in (k["out"] / "varianty").iterdir()) == ["AY06.json", "BF02.json", "BG11.json", "BI03.json"]
    assert {len(res[x]) for x in ("sdvig",)} == {30} and len(res["bez_bumagi"]) == 6


def proverit_reestry_ne_menyayutsya(tmp_path):
    k, _ = K.kuhnya(tmp_path)
    do = _bajty(k["out"])
    pa.zapusk("BG11", "BI03", **k)
    posle = _bajty(k["out"])
    assert all(posle[n] == b for n, b in do.items()), "прежний файл изменён (реестры, свод открытий, карточки)"
    assert set(posle) - set(do) == {f"PARA_BG11_BI03_{s}.csv" for s in ("paket_bez_bumagi", "paket_butstrap", "paket_sdvig", "paket_stroki", "paket_gody", "ryady", "sdelki")} | {"PROSMOTRY.csv"}


def test_reestry_popytok_i_otkrytij_ne_menyayutsya(tmp_path):
    proverit_reestry_ne_menyayutsya(tmp_path)


def test_mutant_pishet_v_svod_otkrytij(tmp_path, monkeypatch):
    """Подложенная ошибка: запуск дописывает строку в `SVOD_OTKRYTIJ.csv` — проверка неизменности реестров обязана упасть."""
    orig = pa.zapisat

    def zapisat(out, *a):
        orig(out, *a)
        with open(out / "SVOD_OTKRYTIJ.csv", "a", encoding="utf-8") as f:
            f.write("BG11,2\n")
    monkeypatch.setattr(pa, "zapisat", zapisat)
    with pytest.raises(AssertionError):
        proverit_reestry_ne_menyayutsya(tmp_path)


def test_tablicy_polny(progon):
    k, _, _, _ = progon
    t = {s: pd.read_csv(k["out"] / f"PARA_BG11_BI03_paket_{s}.csv") for s in ("bez_bumagi", "butstrap", "sdvig", "stroki", "gody")}
    assert list(t["sdvig"].columns) == psc.STOLBCY and set(t["sdvig"]["imya"]) == {r["imya"] for r in pst.zagruzit(k["out"] / "PARA_PAKET_stroki.json")["sdvigi"]}
    assert set(t["sdvig"]["srez"]) == {"osnovnoj", "2022_2025"} and set(t["stroki"]["srez"]) == {"osnovnoj", "2022_2025", "razrabotka"}
    assert set(t["stroki"]["imya"]) == {"osnovnaya", "vesa_sborki_1", "vse_vesa_1", "bez_rezhima", "vhod_pozzhe", "bez_dividendov"} and len(t["stroki"]) == 18
    assert set(t["bez_bumagi"]["imya"]) == {f"bez_{x}" for x in K.BUM3}
    assert len(t["butstrap"]) == 2 and (t["butstrap"]["povtorov"] == 5000).all() and (t["butstrap"][["blok", "zerno"]] == [21, 20261204]).all(axis=None)
    assert (t["butstrap"]["S1_dolya_ne_nizhe_celi"] <= t["butstrap"]["S1_dolya_gt0"] + 1e-12).all()
    assert (t["butstrap"]["oba_dolya_gt0"] <= t["butstrap"][["S1_dolya_gt0", "S2_dolya_gt0"]].min(axis=1) + 1e-12).all()
    assert (t["butstrap"]["S1_p2_5"] <= t["butstrap"]["S1_p97_5"]).all()
    assert len(t["gody"]) >= 1 and "S1_dohodnost_otrezok_pct" in t["gody"].columns
    ry, sd = (pd.read_csv(k["out"] / f"PARA_BG11_BI03_{s}.csv") for s in ("ryady", "sdelki"))
    assert set(ry["period"]) == {"razrabotka", "osnovnoj"} and {"S1", "S2", "stavka_dnya"} <= set(ry.columns)
    assert {"data_vhoda", "vremya_vhoda", "rezultat_doli", "ves_chlena"} <= set(sd.columns) and set(sd["chlen"]) == {"BF02:S1", "AY06:S1", "BF02:S2", "AY06:S2"}
    assert sd["vremya_vhoda"][sd["chlen"].str.startswith("BF02")].notna().all()
    assert ((sd["storona"] == "dlinnaya") | (sd["storona"] == "korotkaya")).all()


# ---------- известный ответ: без бумаги = среднее остальных ----------
def proverit_bez_bumagi(tmp_path):
    rez = K.schitat65(pst.para_sborka(K.napisat_karty(tmp_path), "BG11", "BI03"))
    r = rez[1]
    for sid in ("S1", "S2"):
        rs = getattr(r, sid)
        seti = np.array([rs.ryady[t]["net"] for t in rs.bumagi])
        for i, t in enumerate(rs.bumagi):
            port, _, ostal = sc._portfel_bez(rs, t, r.let, S.stavka_const)
            assert len(ostal) == len(rs.bumagi) - 1 and t not in ostal
            assert port["trading_ret"].values == pytest.approx(np.delete(seti, i, axis=0).mean(axis=0), abs=1e-15)       # среднее остальных, не сумма / n
    stroki = {(x["imya"], x["srez"]): x for x in psc.bez_bumagi(rez, S.stavka_const, K.BUM3)}
    assert len(stroki) == 2 * len(K.BUM3)
    for t in K.BUM3:                                              # шесть показателей без бумаги — независимо: портфель из остальных общими функциями движка
        ostal = tuple(u for u in K.BUM3 if u != t)
        port, met = pokazateli.portfel_ryadov(r.S1.ryady, ostal, S.stavka_const, r.let)
        assert stroki[(f"bez_{t}", "osnovnoj")]["S1_sharpe_izbytochnyj"] == pytest.approx(pokazateli.shest(port, met, r.let)["sharpe_izbytochnyj"])


def test_bez_bumagi_ravno_srednemu_ostalnyh(tmp_path):
    proverit_bez_bumagi(tmp_path)


def test_mutant_bez_bumagi_delit_na_n(monkeypatch, tmp_path):
    def portfel_n(rs, tiker, let, stavka_fn):                     # бумага обнулена, а не убрана: делитель остаётся n
        ry = {t: dict(r, net=np.zeros_like(r["net"]), poz=np.zeros_like(r["poz"])) if t == tiker else r for t, r in rs.ryady.items()}
        port, met = pokazateli.portfel_ryadov(ry, rs.bumagi, stavka_fn, let)
        return port, met, tuple(x for x in rs.bumagi if x != tiker)
    monkeypatch.setattr(sc, "_portfel_bez", portfel_n)
    with pytest.raises(AssertionError):
        proverit_bez_bumagi(tmp_path)


# ---------- веса ----------
def proverit_ves_p10(tmp_path):
    vd = K.napisat_karty(tmp_path)
    baza = pst.para_sborka(vd, "BG11", "BI03")
    r = {x["imya"]: x for x in pst.zagruzit(K.PRAVILA / "PARA_PAKET_stroki.json")["sdvigi"]}["ves_vse_p10"]
    sb, _ = pst.primenit(baza, r["pravki"])
    a, b = K.schitat65(baza)[1], K.schitat65(sb)[1]
    for sid in ("S1", "S2"):
        assert np.abs(getattr(a, sid).port["trading_ret"].values).sum() > 0
        assert getattr(b, sid).port["trading_ret"].values == pytest.approx(1.1 * getattr(a, sid).port["trading_ret"].values, rel=1e-12, abs=1e-15)
        for t in K.BUM3:
            assert getattr(b, sid).ryady[t]["net"] == pytest.approx(1.1 * getattr(a, sid).ryady[t]["net"], rel=1e-12, abs=1e-15)


def test_ves_vse_p10_dayot_ryad_1_1_raza(tmp_path):
    proverit_ves_p10(tmp_path)


def test_mutant_ves_p10_ne_primenyaetsya(tmp_path, monkeypatch):
    """Подложенная ошибка: вес применяется только к стороне S2 — ряд S1 не умножается на 1,1, проверка обязана упасть."""
    orig = pst._zamenit
    monkeypatch.setattr(pst, "_zamenit", lambda sb, imya, storona, f: sb if storona == "S1" else orig(sb, imya, storona, f))
    with pytest.raises(AssertionError):
        proverit_ves_p10(tmp_path)


# ---------- отказ при несовпадении с открытыми числами ----------
def _isportit(kat, delta):
    p = kat / "VOROTA_BG11.csv"
    t = pd.read_csv(p)
    t.loc[t["srez"] == "osnovnoj", "S1_sharpe_izbytochnyj"] += delta
    t.to_csv(p, index=False, float_format="%.12g")


def proverit_otkaz(tmp_path, delta):
    k, _ = K.kuhnya(tmp_path)
    _isportit(k["out"], delta)
    log = []
    k["schitat"] = lambda v: log.append(1) or K.schitat65(v)
    with pytest.raises(pa.Rashozhdenie, match="не совпала"):
        pa.zapusk("BG11", "BI03", **k)
    assert len(log) == 1 and len(pd.read_csv(k["prosmotry"])) == 2           # прочитана только основная пара; остальное не считалось
    assert not (k["out"] / "PARA_BG11_BI03_paket_sdvig.csv").exists()


def test_otkaz_pri_raskhozhdenii(tmp_path):
    proverit_otkaz(tmp_path, 1e-6)


def test_mutant_sverka_otklyuchena(tmp_path, monkeypatch):
    monkeypatch.setattr(pa, "_blizko", lambda a, b: True)
    with pytest.raises(pytest.fail.Exception):                                # расхождение прошло молча — отказа нет, и проверка падает
        proverit_otkaz(tmp_path, 1e-6)


def test_dopustimoe_okruglenie_proxodit(tmp_path):
    k, _ = K.kuhnya(tmp_path)
    _isportit(k["out"], 5e-11)
    pa.zapusk("BG11", "BI03", **{**k, "spisok": None})


def test_main_kody_vozvrata(monkeypatch, tmp_path):
    for isklyuchenie, kod in ((pa.Otkaz("x"), 2), (pa.Rashozhdenie("y"), 3)):
        def padenie(*a, **kw):
            raise isklyuchenie
        monkeypatch.setattr(pa, "zapusk", padenie)
        assert pa.main(["--s1", "BG11", "--s2", "BI03", "--out", str(tmp_path)]) == kod


def test_otkaz_ne_otkrytyj_variant(tmp_path):
    k, _ = K.kuhnya(tmp_path)
    (k["out"] / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nBG11,t,kk0,dd0\n", encoding="utf-8")
    k["schitat"] = lambda v: pytest.fail("чтение при отказе")
    with pytest.raises(pa.Otkaz, match="не числится"):
        pa.zapusk("BG11", "BI03", **k)
    assert not k["prosmotry"].exists()


# ---------- резка дат ----------
def parquet_sint(katalog, s_pozdnimi):
    daty = ["2026-01-30", "2026-02-02", "2026-02-03"] + (["2026-03-05"] if s_pozdnimi else [])
    df = pd.DataFrame({"datetime": pd.to_datetime(daty), "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "sessiya": "den", "ticker": "AFLT"})
    (katalog / "vorota").mkdir(parents=True)
    df.to_parquet(katalog / "vorota" / "bars_1d.parquet")


def zagruzit(katalog, monkeypatch, tmp_path):
    reestr = tmp_path / "R.csv"
    reestr.write_text("variant,vremya,sha_koda,sha_dannyh\nT1,t,k,d\n", encoding="utf-8")
    monkeypatch.setenv(d.TOKEN_ENV, d._token(["T1", "t", "k", "d"]))
    return d.zagruzit("1d", "vorota", katalog=katalog, reestr=reestr)


def proverit_rezku(tmp_path, monkeypatch):
    parquet_sint(tmp_path / "ch", False)
    parquet_sint(tmp_path / "gr", True)
    chistyj = zagruzit(tmp_path / "ch", monkeypatch, tmp_path)["AFLT"]
    assert chistyj["datetime"].max() <= pd.Timestamp("2026-02-03")
    try:
        gryaznyj = zagruzit(tmp_path / "gr", monkeypatch, tmp_path)["AFLT"]
    except AssertionError:                                                    # файл с барами после границы загрузчик отвергает целиком
        return
    assert gryaznyj["datetime"].max() < pd.Timestamp("2026-03-02") and gryaznyj.equals(chistyj)


def test_rezka_dat_zagruzchik_vorot(tmp_path, monkeypatch):
    proverit_rezku(tmp_path, monkeypatch)


def test_mutant_rezka_dat_snyata(tmp_path, monkeypatch):
    monkeypatch.setitem(d.KONEC, "vorota", pd.Timestamp("2026-12-31"))
    monkeypatch.setattr(d, "proverit_granicu", lambda df, chast: None)
    with pytest.raises(AssertionError):
        proverit_rezku(tmp_path, monkeypatch)


def test_chtenie_otkrytogo_tolko_cherez_vorota_i_rezku(tmp_path, monkeypatch):
    """Без подмен `schitat`: открытый период читается только через счётчик ворот (`vorota_ustoj._schetchik`, граница `VOROTA_KONEC` < 2026-03-02), разработка — `krug.istochnik_razrabotki`."""
    k, _ = K.kuhnya(tmp_path)
    vyzovy = []
    monkeypatch.setattr(vu, "_schetchik", lambda ist, st, tab: vyzovy.append("vorota") or (K.schitat65, S.stavka_const))
    monkeypatch.setattr(pa, "_schetchik_razrabotki", lambda: vyzovy.append("razrabotka") or K.schitat65)
    k.pop("schitat"), k.pop("schitat_razr"), k.pop("stavka_fn")
    pa.zapusk("BG11", "BI03", **k)
    assert vyzovy == ["vorota", "razrabotka"] and d.VOROTA_KONEC < pd.Timestamp("2026-03-02") and d.KONEC["vorota"] == d.VOROTA_KONEC
