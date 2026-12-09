"""K66: запуск `para_paket_sdelki.zapusk` на синтетике — просмотры до чтения (по две строки на имя), повтор побайтно, отказ при нарушении тождества, реестры не пишутся, резка дат; мутанты.
Только синтетика во временных каталогах; открытый период, файлы ворот и `out/pravila/vorota/` не читаются."""
import pandas as pd
import pytest

import kontr_pr_k65 as K
import kontr_pr_k66 as T
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import dannye_tf as d, para_paket as pa, para_paket_kapital as pk, para_paket_schet as psc, para_paket_sdelki as sd, para_paket_zaem as pz, vorota_ustoj as vu

POLYA = ["variant", "vid", "chto", "vremya", "sha_koda", "sha_dannyh"]
IMENA = {f"kapital_{k}_{x}" for k in (10, 50, 100) for x in (10, 25)} | {f"zaem_{r}" for r in (5, 10, 15, 20, 30, 50)} | {"zaem_porog"}
VYHODY = {f"PARA_BG11_BI03_{s}.csv" for s in ("sdelki_podrobno", "paket_kapital", "paket_zaem")}


@pytest.fixture(autouse=True)
def _porog_nebolshoj(monkeypatch):
    monkeypatch.setattr(pz, "POROG_MAKS", 3.0)           # сетка порога на синтетике — до 3 % (на настоящих данных 200 %)


@pytest.fixture(scope="module")
def progon(tmp_path_factory):
    pz.POROG_MAKS, staroe = 3.0, pz.POROG_MAKS
    try:
        log = []
        k, baza = T.kuhnya66(tmp_path_factory.mktemp("p66"), log)
        return k, log, sd.zapusk("BG11", "BI03", **k)
    finally:
        pz.POROG_MAKS = staroe


def _bajty(kat):
    return {p.name: p.read_bytes() for p in sorted(kat.iterdir()) if p.is_file()}


def test_prosmotry_do_chteniya(progon):
    k, log, _ = progon
    pr = pd.read_csv(k["prosmotry"])
    assert list(pr.columns) == POLYA and len(pr) == 2 * len(IMENA) == 26
    assert log and log[0] == 26 and set(log) == {26}                                         # к первому чтению (и ко всем следующим) реестр записан целиком
    assert set(pr["vid"]) == {"para_stroka"} and set(pr["chto"]) == IMENA and set(pr["variant"]) == {"BG11", "BI03"}
    assert pr.groupby("chto").size().eq(2).all() and set(pr["sha_dannyh"]) == {"dd0"} and set(pr["sha_koda"]) == {"kk1"}


def proverit_do_chteniya(tmp_path):
    log = []
    k, _ = T.kuhnya66(tmp_path, log)
    sd.zapusk("BG11", "BI03", **k)
    assert log[0] == 26, "реестр просмотров не записан до чтения"


def test_reestr_do_chteniya_proveren(tmp_path):
    proverit_do_chteniya(tmp_path)


def test_mutant_prosmotr_posle_chteniya(tmp_path, monkeypatch):
    """Подложенная ошибка: запись просмотров заменена пустой (запись «после») — проверка «до чтения» обязана упасть."""
    monkeypatch.setattr(vu, "zapisat_prosmotry", lambda *a, **kw: 0)
    with pytest.raises(AssertionError, match="до чтения"):
        proverit_do_chteniya(tmp_path)


def test_povtor_bez_novyh_strok_pobajtno(progon):
    k, _, _ = progon
    do = _bajty(k["out"])
    sd.zapusk("BG11", "BI03", **k)
    assert _bajty(k["out"]) == do and len(pd.read_csv(k["prosmotry"])) == 26


def test_vyhody_polnye_i_reestry_ne_pishutsya(progon, tmp_path):
    k, _, res = progon
    imena = set(_bajty(k["out"]))
    assert VYHODY <= imena and not any(n.startswith(("SVOD", "VOROTA_REESTR")) and n not in {"SVOD_OTKRYTIJ.csv", "VOROTA_REESTR.csv"} for n in imena)
    assert (k["out"] / "VOROTA_REESTR.csv").read_text(encoding="utf-8").count("\n") == 3 and len(pd.read_csv(k["out"] / "SVOD_OTKRYTIJ.csv")) == 2
    kap, zaem, sdl = (pd.read_csv(k["out"] / f"PARA_BG11_BI03_{s}.csv") for s in ("paket_kapital", "paket_zaem", "sdelki_podrobno"))
    assert list(kap.columns[:len(psc.STOLBCY)]) == psc.STOLBCY and list(zaem.columns[:len(psc.STOLBCY)]) == psc.STOLBCY
    assert len(kap) == 18 and set(kap["srez"]) == {"osnovnoj", "2022_2025", "razrabotka"} and set(kap["imya"]) == {n for n in IMENA if n.startswith("kapital")}
    assert len(zaem) == 39 and set(zaem["imya"]) == {n for n in IMENA if n.startswith("zaem")} and set(zaem["schet"]) == {"a", "b"}
    assert set(sdl["period"]) == {"osnovnoj", "razrabotka"} and list(sdl.columns) == sd.STOLBCY and (sdl["oborot_bar1"] > 0).all()
    assert len(res["sdelki"]) == len(sdl) and not any(x.endswith("_REESTR.csv") and x != "VOROTA_REESTR.csv" for x in imena)


def test_reestry_popytok_i_otkrytij_ne_menyayutsya(tmp_path):
    k, _ = T.kuhnya66(tmp_path)
    do = _bajty(k["out"])
    sd.zapusk("BG11", "BI03", **k)
    posle = _bajty(k["out"])
    assert all(posle[n] == b for n, b in do.items()), "прежний файл изменён (реестры, свод открытий, карточки, ряды)"
    assert set(posle) - set(do) == VYHODY | {"PROSMOTRY.csv"}


def test_mutant_pishet_v_svod_otkrytij(tmp_path, monkeypatch):
    """Подложенная ошибка: запуск дописывает строку в `SVOD_OTKRYTIJ.csv` — проверка неизменности реестров обязана упасть."""
    k, _ = T.kuhnya66(tmp_path)
    do = _bajty(k["out"])
    orig = pk.stroki

    def stroki(*a, **kw):
        with open(k["out"] / "SVOD_OTKRYTIJ.csv", "a", encoding="utf-8") as f:
            f.write("BG11,2\n")
        return orig(*a, **kw)
    monkeypatch.setattr(pk, "stroki", stroki)
    sd.zapusk("BG11", "BI03", **k)
    posle = _bajty(k["out"])
    with pytest.raises(AssertionError):
        assert all(posle[n] == b for n, b in do.items())


def test_otkaz_pri_narushenii_tozhdestva(tmp_path):
    """Файл рядов отличается на 1e-6 в одном дне: код возврата ≠ 0 (`Rashozhdenie`), строки не посчитаны и не записаны."""
    k, _ = T.kuhnya66(tmp_path)
    p = k["vhod"] / "PARA_BG11_BI03_ryady.csv"
    t = pd.read_csv(p)
    i = t.index[t["period"] == "osnovnoj"][10]
    t.loc[i, "S1_torg"] += 1e-6
    t.to_csv(p, index=False, float_format="%.12g")
    with pytest.raises(sd.Rashozhdenie, match="не совпал"):
        sd.zapusk("BG11", "BI03", **k)
    assert not any((k["out"] / n).exists() for n in VYHODY)


def test_mutant_tozhdestvo_ne_proveryaetsya(tmp_path, monkeypatch):
    """Подложенная ошибка: сверка рядов отключена — отказа нет, и проверка отказа падает."""
    monkeypatch.setattr(sd, "sverit_ryady", lambda *a, **kw: None)
    with pytest.raises(pytest.fail.Exception):
        k, _ = T.kuhnya66(tmp_path)
        p = k["vhod"] / "PARA_BG11_BI03_ryady.csv"
        t = pd.read_csv(p)
        t.loc[t.index[10], "S1_torg"] += 1e-6
        t.to_csv(p, index=False, float_format="%.12g")
        try:
            sd.zapusk("BG11", "BI03", **k)
        except sd.Rashozhdenie:
            return
        pytest.fail("тождество не проверено: расхождение прошло молча")


def test_dopustimoe_okruglenie_fajla_proxodit(tmp_path):
    k, _ = T.kuhnya66(tmp_path)
    p = k["vhod"] / "PARA_BG11_BI03_ryady.csv"
    t = pd.read_csv(p)
    t.to_csv(p, index=False, float_format="%.10g")                      # как пишет K65
    sd.zapusk("BG11", "BI03", **k)


def test_main_kody_vozvrata(monkeypatch, tmp_path):
    for isklyuchenie, kod in ((sd.Otkaz("x"), 2), (sd.Rashozhdenie("y"), 3)):
        def padenie(*a, **kw):
            raise isklyuchenie
        monkeypatch.setattr(sd, "zapusk", padenie)
        assert sd.main(["--s1", "BG11", "--s2", "BI03", "--out", str(tmp_path)]) == kod


def test_otkaz_ne_otkrytyj_variant(tmp_path):
    k, _ = T.kuhnya66(tmp_path)
    (k["vhod"] / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nBG11,t,kk0,dd0\n", encoding="utf-8")
    k["schitat"] = lambda v: pytest.fail("чтение при отказе")
    with pytest.raises(sd.Otkaz, match="не числится"):
        sd.zapusk("BG11", "BI03", **k)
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
    """Без подмен `schitat`: открытый период читается только через счётчик ворот (граница `VOROTA_KONEC` < 2026-03-02), разработка — `krug.istochnik_razrabotki` (в `para_paket._schetchik_razrabotki`)."""
    k, _ = T.kuhnya66(tmp_path)
    vyzovy = []
    monkeypatch.setattr(vu, "_schetchik", lambda ist, st, tab: vyzovy.append("vorota") or (K.schitat65, S.stavka_const))
    monkeypatch.setattr(pa, "_schetchik_razrabotki", lambda: vyzovy.append("razrabotka") or K.schitat65)
    k.pop("schitat"), k.pop("schitat_razr"), k.pop("stavka_fn")
    sd.zapusk("BG11", "BI03", **k)
    assert vyzovy == ["vorota", "razrabotka"] and d.VOROTA_KONEC < pd.Timestamp("2026-03-02") and d.KONEC["vorota"] == d.VOROTA_KONEC
