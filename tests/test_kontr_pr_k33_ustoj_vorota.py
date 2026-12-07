"""K33: точная устойчивость открытого варианта — известные ответы, замок до чтения, повтор, отказ, бутстрап, список сдвигов, резка дат, мутанты.
Только синтетика во временных каталогах; открытый период, файл ворот и `out/pravila/vorota/` не читаются."""
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import dannye_tf as d, paket_ustoj, pokazateli, pokazateli_schet as ps, sborka_zagruzka, variant
from moex_volatility.kontr.pravila import vorota_ustoj as vu, vorota_ustoj_schet as sc

PRAVILA = Path(__file__).resolve().parents[1] / "docs" / "plany" / "kontr" / "pravila"
IMENA_I06 = ["vhod.okno=20", "vhod.okno=100", "vhod.porog=1.5", "vhod.porog=2.5", "vyhod.max_bar=3", "vyhod.max_bar=10",
             "trend.okno=150", "trend.okno=250", "rynok.okno=100", "rynok.okno=300"]
KARTA = {"id": "T1", "dividendy": True, "den": "osnovnaya",
         **{s: {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye",
                "vhod": {"okno": 50, "porog": 2.0, "razvorot": False, "baza": "otnositelno_indeksa"},
                "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False},
                "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 200},
                "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "atr_okno": 14, "pauza": 0, "max_bar": 5},
                "parametry": {"rezhim": "postoyannye"}} for s in ("S1", "S2")}}


# ---------- придуманные данные ----------
def stavka0(daty):
    return np.zeros(len(daty)), np.zeros(len(daty))


def rez_sint(sdvig=0.0, seed=1, T=60, bumagi=variant.BUMAGI, mu=0.0005):
    """{e: Rezultat} движка на придуманных рядах: доходность бумаги i за день — нормальная; ставка 0 (ФДР и маржи нет)."""
    rng = np.random.default_rng(seed)
    dni = pd.bdate_range("2022-01-03", periods=T).values.astype("datetime64[D]")
    ry = {t: {"dni": dni, "net": rng.normal(mu + sdvig, 0.01, T), "q": np.full(T, 0.5), "poz": np.full(T, 0.5)} for t in bumagi}
    kal = (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-02-03"))
    let = pokazateli.let_perioda(*kal)
    port, met = pokazateli.portfel_ryadov(ry, tuple(bumagi), stavka0, let)
    rs = ps.RezStr(port, met, pokazateli.shest(port, met, let), np.zeros((3, 4)), {t: np.zeros((1, 4)) for t in bumagi}, tuple(bumagi), ry)
    return {e: ps.Rezultat(e, "синтетика", rs, rs, 1.0, {}, "kalendarnaya", kal, let) for e in (0, 1)}


def sharpe_nezavisimo(net_po_bumagam, let):
    """Шарп избыточный по определению: mean(excess)·√(T/G) / std(total, ddof = 1) при ставке 0 (excess = total = среднее по бумагам)."""
    x = np.mean(net_po_bumagam, axis=0)
    return float(x.mean() * np.sqrt(len(x) / let) / x.std(ddof=1))


# ---------- (1) без бумаги ----------
def proverit_bez_bumagi():
    rez = rez_sint()
    let, rs = rez[0].let, rez[0].S1
    seti = np.array([rs.ryady[t]["net"] for t in rs.bumagi])
    for i, t in enumerate(rs.bumagi):
        port, _, ostal = sc._portfel_bez(rs, t, let, stavka0)
        ostalnye = np.delete(seti, i, axis=0)
        assert len(ostal) == len(rs.bumagi) - 1 and t not in ostal
        assert port["trading_ret"].values == pytest.approx(ostalnye.mean(axis=0), abs=1e-15)      # среднее остальных 16, не сумма / 17
    stroki = [r for r in sc.bez_bumagi("T1", "s_dividendami", rez, stavka0) if r["ispolnenie"] == "zakrytie_t" and r["strategiya"] == "S1"]
    assert stroki[0]["bez_bumagi"] == "(все 17)" and len(stroki) == 18
    assert stroki[0]["sharpe_izbytochnyj"] == pytest.approx(sharpe_nezavisimo(seti, let))
    for i, r in enumerate(stroki[1:]):
        assert r["sharpe_izbytochnyj"] == pytest.approx(sharpe_nezavisimo(np.delete(seti, i, axis=0), let))


def test_bez_bumagi_ravno_srednemu_ostalnyh():
    proverit_bez_bumagi()


def test_mutant_bez_bumagi_delit_na_17(monkeypatch):
    def portfel17(rs, tiker, let, stavka_fn):          # бумага обнулена, а не убрана: делитель остаётся 17
        ry = {t: dict(r, net=np.zeros_like(r["net"]), poz=np.zeros_like(r["poz"])) if t == tiker else r for t, r in rs.ryady.items()}
        port, met = pokazateli.portfel_ryadov(ry, rs.bumagi, stavka_fn, let)
        return port, met, tuple(x for x in rs.bumagi if x != tiker)
    monkeypatch.setattr(sc, "_portfel_bez", portfel17)
    with pytest.raises(AssertionError):
        proverit_bez_bumagi()


# ---------- (5) бутстрап ----------
def test_butstrap_zerno_i_interval():
    rez = rez_sint(T=1000, mu=0.002)
    r = rez[0]
    a = sc.butstrap_sharpe(r.S1.port["excess_ret"].values, r.S1.port["total_ret"].values, len(r.S1.port) / r.let)
    b = sc.butstrap_sharpe(r.S1.port["excess_ret"].values, r.S1.port["total_ret"].values, len(r.S1.port) / r.let)
    c = sc.butstrap_sharpe(r.S1.port["excess_ret"].values, r.S1.port["total_ret"].values, len(r.S1.port) / r.let, zerno=1)
    assert (a == b).all() and not (a == c).all() and len(a) == sc.N_BOOT           # зерно фиксировано, другое зерно — другие повторы
    for s in sc.butstrap("T1", "s_dividendami", rez):
        if s["strategiya"] != "S1":
            continue
        assert s["p2_5"] <= s["sharpe"] <= s["p97_5"] and s["dolya_gt0"] > 0.9 and s["povtorov"] == 5000 and s["blok"] == 21
    assert (sc.BLOK, sc.N_BOOT, sc.ZERNO) == (21, 5000, 20261204)
    from moex_volatility.kontr.chestnyj import krug_dsr
    assert (krug_dsr.BLOK, krug_dsr.N_BOOT, krug_dsr.ZERNO) == (sc.BLOK, sc.N_BOOT, sc.ZERNO)


def proverit_butstrap_cikl():
    """Известный ответ: те же скользящие блоки, Шарп каждого повтора — по определению (ddof = 1), циклом."""
    rng = np.random.default_rng(5)
    x = rng.normal(0.001, 0.01, 200)
    got = sc.butstrap_sharpe(x, x, 252.0, n=40)
    r = np.random.default_rng(sc.ZERNO)
    start = r.integers(0, len(x) - 21 + 1, (40, -(-len(x) // 21)))
    for k in range(40):
        y = np.concatenate([x[s:s + 21] for s in start[k]])[:len(x)]
        assert got[k] == pytest.approx(y.mean() * np.sqrt(252.0) / y.std(ddof=1), rel=1e-12)


def test_butstrap_po_opredeleniyu():
    proverit_butstrap_cikl()


def test_mutant_butstrap_ddof0(monkeypatch):
    monkeypatch.setattr(sc, "DDOF", 0)
    with pytest.raises(AssertionError):
        proverit_butstrap_cikl()


# ---------- (6) сдвиги ----------
def test_sdvigi_kak_u_paketa_na_razrabotke():
    spisok = sc.spisok_sdvigov(PRAVILA / "USTOJCHIVOST_I06_sdvig.csv")
    assert [s[0] for s in spisok] == IMENA_I06
    df = pd.read_csv(PRAVILA / "USTOJCHIVOST_I06_sdvig.csv")
    est = {paket_ustoj._metka(r.parametr, r.znachenie) for r in df[df["bazovoe"] == 0].itertuples()}
    assert est == set(IMENA_I06)                                      # те же имена, что в 5б `PAKET_I06.md` (его `_metka`)
    assert len(vu.nuzhnye(IMENA_I06)) == 17 + 10 + 1                  # строк реестра просмотров для I06


def test_primenit_sdvig_obe_strategii():
    v = sborka_zagruzka.zagruzit(PRAVILA / "varianty" / "I06.json")
    for put, z, chto in (("vhod.okno", 20.0, lambda p: p.vhod.okno), ("rynok.okno", 300.0, lambda p: p.rynok.okno), ("vyhod.max_bar", 3.0, lambda p: p.vyhod.max_bar)):
        w = sc.primenit_sdvig(v, put, z)
        assert chto(w.S1) == z and chto(w.S2) == z and chto(v.S1) != z
        assert w.dividendy == v.dividendy and w.den == v.den


# ---------- сценарий: замок до чтения, повтор, отказ ----------
def kuhnya(tmp_path, sha="dd0"):
    kart = tmp_path / "varianty"
    kart.mkdir()
    (kart / "T1.json").write_text(json.dumps(KARTA), encoding="utf-8")
    doc = tmp_path / "doc"
    doc.mkdir()
    pd.DataFrame([("окно входа (vhod.okno)", z, b, e) for z, b in ((50, 1), (20, 0), (100, 0)) for e in ("zakrytie_t", "otkrytie_t1")]
                 + [("порог (vhod.porog)", 2.5, 0, "zakrytie_t")], columns=["parametr", "znachenie", "bazovoe", "ispolnenie"]).to_csv(
        doc / "USTOJCHIVOST_T1_sdvig.csv", index=False)
    (doc / "VOROTA_REESTR.csv").write_text(f"variant,vremya,sha_koda,sha_dannyh\nT1,2026-12-05T00:00:00+0300,kk0,{sha}\n", encoding="utf-8")
    ist = SimpleNamespace(sha_dannyh=lambda: "dd0", sha_koda=lambda: "kk1", TOKEN_ENV="KONTR_VOROTA_TOKEN")
    return dict(istochnik=ist, varianty_dir=kart, doc=doc, reestr=doc / "VOROTA_REESTR.csv", prosmotry=tmp_path / "PROSMOTRY.csv", stavka_fn=stavka0,
                out=tmp_path / "out")


def schetchik(log, prosmotry, chislo_strok):
    def schitat(v):
        if not log:                                  # первое же «чтение данных»: реестр просмотров обязан быть записан целиком
            assert prosmotry.exists(), "реестр просмотров не записан до чтения"
            assert len(pd.read_csv(prosmotry)) == chislo_strok
        log.append(v.S1.vhod.okno)
        return rez_sint(sdvig=v.S1.vhod.okno * 1e-5 + v.S1.vhod.porog * 1e-4, T=80)
    return schitat


def zapustit(k, log, chislo=21):
    return vu.zapusk("T1", k["out"], istochnik=k["istochnik"], varianty_dir=k["varianty_dir"], doc=k["doc"], reestr=k["reestr"], prosmotry=k["prosmotry"],
                     schitat=schetchik(log, k["prosmotry"], chislo), stavka_fn=k["stavka_fn"])


def test_reestr_do_chteniya(tmp_path):
    k, log = kuhnya(tmp_path), []
    zapustit(k, log)
    pr = pd.read_csv(k["prosmotry"])
    assert list(pr.columns) == ["variant", "vid", "chto", "vremya", "sha_koda", "sha_dannyh"] and len(log) == 2 + 3     # две базы + три сдвига
    assert pr["vid"].value_counts().to_dict() == {"bez_bumagi": 17, "sdvig": 3, "butstrap": 1}
    assert set(pr["sha_koda"]) == {"kk1"} and set(pr["sha_dannyh"]) == {"dd0"}
    assert set(pr[pr.vid == "sdvig"]["chto"]) == {"vhod.okno=20", "vhod.okno=100", "vhod.porog=2.5"}


def test_mutant_reestr_posle_chteniya(tmp_path, monkeypatch):
    k = kuhnya(tmp_path)
    monkeypatch.setattr(vu, "zapisat_prosmotry", lambda *a, **kw: 0)              # запись «после»: до чтения её нет
    with pytest.raises(AssertionError, match="до чтения"):
        zapustit(k, [])


def test_povtor_bez_novyh_strok_pobajtno(tmp_path):
    k = kuhnya(tmp_path)
    zapustit(k, [])
    pr1, f1 = k["prosmotry"].read_bytes(), {p.name: p.read_bytes() for p in k["out"].iterdir()}
    zapustit(k, [])
    assert k["prosmotry"].read_bytes() == pr1                                        # ни одной новой строки, прежние не тронуты
    f2 = {p.name: p.read_bytes() for p in k["out"].iterdir()}
    assert f1 == f2 and len(f1) == 4 and "PAKET_T1_ustoj_2226.md" in f1
    for t in f1["PAKET_T1_ustoj_2226.md"].decode().splitlines():
        if t and not t.startswith(("*", "#", "Статус", "Блок")) and not t.endswith((":", "`")):
            assert len(t) <= 60, t


def test_povtor_dopisyvaet_tolko_novoe(tmp_path):
    p = tmp_path / "P.csv"
    assert vu.zapisat_prosmotry(p, "T1", [("sdvig", "a=1")], "k", "d") == 1
    assert vu.zapisat_prosmotry(p, "T1", [("sdvig", "a=1"), ("sdvig", "a=2")], "k", "d") == 1
    assert vu.zapisat_prosmotry(p, "T2", [("sdvig", "a=1")], "k", "d") == 1 and len(pd.read_csv(p)) == 3


def test_otkaz_ne_otkrytyj_variant_i_hesh(tmp_path):
    k = kuhnya(tmp_path)
    with pytest.raises(vu.Otkaz, match="не числится"):
        vu.zapusk("T9", k["out"], istochnik=k["istochnik"], varianty_dir=k["varianty_dir"], doc=k["doc"], reestr=k["reestr"], prosmotry=k["prosmotry"],
                  schitat=lambda v: pytest.fail("чтение при отказе"), stavka_fn=stavka0)
    k["istochnik"].sha_dannyh = lambda: "другой"
    with pytest.raises(vu.Otkaz, match="хэш данных"):
        zapustit(k, [])
    assert not k["prosmotry"].exists() and not k["out"].exists()                     # отказ: ни строк реестра, ни выходов
    assert vu.main(["--variant", "../x", "--out", str(tmp_path)]) == 2


# ---------- (7) резка дат ----------
def parquet_sint(katalog, s_pozdnimi):
    daty = ["2026-01-30", "2026-02-02", "2026-02-03"] + (["2026-03-05"] if s_pozdnimi else [])
    df = pd.DataFrame({"datetime": pd.to_datetime(daty), "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0, "volume": 1.0, "sessiya": "den",
                       "ticker": "AFLT"})
    (katalog / "vorota").mkdir(parents=True)
    df.to_parquet(katalog / "vorota" / "bars_1d.parquet")


def zagruzit_s_tokenom(katalog, monkeypatch, tmp_path):
    stroka = ["T1", "t", "k", "d"]
    reestr = tmp_path / "R.csv"
    reestr.write_text("variant,vremya,sha_koda,sha_dannyh\nT1,t,k,d\n", encoding="utf-8")
    monkeypatch.setenv(d.TOKEN_ENV, d._token(stroka))
    return d.zagruzit("1d", "vorota", katalog=katalog, reestr=reestr)


def proverit_rezku(katalog, monkeypatch, tmp_path):
    chistyj = zagruzit_s_tokenom(katalog / "ch", monkeypatch, tmp_path)["AFLT"]
    assert chistyj["datetime"].max() <= pd.Timestamp("2026-02-03")
    try:
        gryaznyj = zagruzit_s_tokenom(katalog / "gr", monkeypatch, tmp_path)["AFLT"]
    except AssertionError:                                    # файл с барами после границы загрузчик отвергает целиком
        return
    assert gryaznyj["datetime"].max() < pd.Timestamp("2026-03-02")          # либо строки ≥ 02.03.2026 не вошли — иначе нарушение
    assert gryaznyj.equals(chistyj)


def test_rezka_dat_stroka_posle_granicy_ne_vliyaet(tmp_path, monkeypatch):
    parquet_sint(tmp_path / "ch", False)
    parquet_sint(tmp_path / "gr", True)
    proverit_rezku(tmp_path, monkeypatch, tmp_path)


def test_mutant_chtenie_za_granicej(tmp_path, monkeypatch):
    parquet_sint(tmp_path / "ch", False)
    parquet_sint(tmp_path / "gr", True)
    monkeypatch.setitem(d.KONEC, "vorota", pd.Timestamp("2026-12-31"))            # граница снята: строка 05.03.2026 читается
    monkeypatch.setattr(d, "proverit_granicu", lambda df, chast: None)
    with pytest.raises(AssertionError):
        proverit_rezku(tmp_path, monkeypatch, tmp_path)
