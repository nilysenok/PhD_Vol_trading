"""K40: точная устойчивость AC01 (зависимость бумаг через `maks_signalov` принята), сдвиги карточки 25 по одной стратегии, устойчивость на разработке (формат файлов), пакет AC01."""
import dataclasses
import shutil

import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED, ZAKR, rez_sint, stavka0
from moex_volatility.kontr.pravila import paket, paket_tablicy as pt, paket_ustoj_razr as pr, sborka_zagruzka, vorota_ustoj as vu, vorota_ustoj_schet as sc

IMENA_AC01 = ["maks_sig=3", "maks_sig=7", "porog@S1=1.5", "porog@S1=2.5", "porog@S2=3", "porog@S2=5", "cel=0.25", "cel=0.75"]


def ac01():
    return sborka_zagruzka.zagruzit(PRAVILA / "varianty" / "AC01.json")


# ---------- допуск варианта ----------
def test_ac01_dopuskaetsya_s_maks_signalov():
    v = ac01()
    vu.proverit_variant(v)
    assert ("razryv_otkr.maks_signalov", False) in vu.svyazi(v.S1) and ("razryv_otkr.maks_signalov", False) in vu.svyazi(v.S2)


def test_mutant_maks_signalov_otkaz(monkeypatch):
    orig = vu.svyazi
    monkeypatch.setattr(vu, "svyazi", lambda p: [(n, True if n.endswith("maks_signalov") else x) for n, x in orig(p)])
    with pytest.raises(vu.Otkaz):
        test_ac01_dopuskaetsya_s_maks_signalov()


def test_otkaz_ostalnym_svyazam():
    v = ac01()
    s1 = dataclasses.replace(v.S1, otbor=dataclasses.replace(v.S1.otbor, n_sil=3))               # отбор по силе сигнала: бумаги связаны рангом
    with pytest.raises(vu.Otkaz, match="otbor.n_sil"):
        vu.proverit_variant(dataclasses.replace(v, S1=s1))
    s2 = dataclasses.replace(v.S2, parametry=dataclasses.replace(v.S2.parametry, rezhim="podbor"))
    with pytest.raises(vu.Otkaz, match="parametry"):
        vu.proverit_variant(dataclasses.replace(v, S2=s2))


# ---------- сдвиги по одной стратегии ----------
def test_sdvigi_karty_25_po_strategiyam():
    v = ac01()
    a = sc.primenit_sdvig(v, "porog@S1", 1.5)
    assert (a.S1.razryv_otkr.porog, a.S2.razryv_otkr.porog) == (1.5, 4.0)
    b = sc.primenit_sdvig(v, "porog@S2", 5.0)
    assert (b.S1.razryv_otkr.porog, b.S2.razryv_otkr.porog) == (2.0, 5.0)
    c = sc.primenit_sdvig(v, "maks_sig", 3.0)
    assert (c.S1.razryv_otkr.maks_signalov, c.S2.razryv_otkr.maks_signalov) == (3, 3) and isinstance(c.S1.razryv_otkr.maks_signalov, int)
    e = sc.primenit_sdvig(v, "cel", 0.25)
    assert (e.S1.razryv_otkr.cel, e.S2.razryv_otkr.cel) == (0.25, 0.25) and e.dividendy == v.dividendy
    with pytest.raises(ValueError):
        sc.primenit_sdvig(v, "porog@S3", 1.0)


def test_mutant_sdvig_v_obeih_strategiyah(monkeypatch):
    monkeypatch.setattr(sc, "SID", ("S1", "S2"))
    orig = sc.primenit_sdvig
    monkeypatch.setattr(sc, "primenit_sdvig", lambda v, put, z: orig(v, put.partition("@")[0], z))        # суффикс @S1 потерян
    with pytest.raises(AssertionError):
        test_sdvigi_karty_25_po_strategiyam()


def test_spisok_sdvigov_kak_u_karty_25():
    assert [s[0] for s in pr.spisok_razryva()] == IMENA_AC01
    assert [s[0] for s in sc.spisok_sdvigov(PRAVILA / "USTOJCHIVOST_AC01_sdvig.csv")] == IMENA_AC01       # файл разработки задаёт список для ворот
    assert len(vu.nuzhnye(IMENA_AC01)) == 17 + 8 + 1                                                      # строк `PROSMOTRY.csv` для AC01 за первый запуск


# ---------- формат файлов устойчивости на разработке ----------
def test_ustoj_razrabotki_format_kak_u_i06():
    v = ac01()
    baza = rez_sint(T=300, mu=0.002)
    shifted = rez_sint(seed1=9, seed2=8, T=300, mu=0.002, sdelok=10)
    tabl = pr.schitat("AC01", v, lambda x: shifted if x != dataclasses.replace(v, dividendy=True) else baza, stavka0)
    for t, imya in zip(tabl, ("bez_bumagi", "sdvig", "butstrap")):
        dop = ["b_S1", "bez3_S1", "e_S1", "b_S2", "bez3_S2", "e_S2"] if imya == "sdvig" else []       # K40b: внутридневной вариант — условия по стратегиям
        assert list(t.columns) == list(pd.read_csv(PRAVILA / f"USTOJCHIVOST_I06_{imya}.csv").columns) + dop, imya
    bb, sd, bs = tabl
    assert len(bb) == 2 * 2 * 18 and set(bb["tip"]) == {"все", "бумага"}
    assert len(sd) == 4 * 2 + 8 * 2 and set(sd[sd.bazovoe == 1]["znachenie"]) == {5, 2.0, 4.0, 0.5}
    assert (sd[sd.bazovoe == 0]["malo_sdelok"] == 1).all() and (sd[sd.bazovoe == 0]["b_vypolneno"] == 0).all()     # 10 сделок < 50: (б) не сохраняется
    assert (sd[sd.bazovoe == 1]["malo_sdelok"] == 0).all()
    assert len(bs) == 6 and bs["strategiya"].str.contains("оба").sum() == 2


def test_ustoj_razrabotki_fajly_na_razrabotke_ravny_krug25():
    """Базовые строки файла разработки = строки `KRUG_25.csv` AC01 (Шарп S1, S2 на обоих исполнениях)."""
    k = pd.read_csv(PRAVILA / "KRUG_25.csv")
    k = k[k["variant"] == "AC01"].set_index("ispolnenie")
    sd = pd.read_csv(PRAVILA / "USTOJCHIVOST_AC01_sdvig.csv")
    for e in (ZAKR, SLED):
        b = sd[(sd.bazovoe == 1) & (sd.ispolnenie == e)].iloc[0]
        assert b["sharpe_S1"] == pytest.approx(k.loc[e, "S1_sharpe_izbytochnyj"], abs=1e-8) and b["sharpe_S2"] == pytest.approx(k.loc[e, "S2_sharpe_izbytochnyj"], abs=1e-8)


# ---------- сценарий ворот на AC01 (синтетика) ----------
def test_zapusk_ac01_chislo_chtenij(tmp_path):
    kart = tmp_path / "varianty"
    kart.mkdir()
    shutil.copy(PRAVILA / "varianty" / "AC01.json", kart / "AC01.json")
    doc = tmp_path / "doc"
    doc.mkdir()
    shutil.copy(PRAVILA / "USTOJCHIVOST_AC01_sdvig.csv", doc / "USTOJCHIVOST_AC01_sdvig.csv")
    (doc / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nAC01,t,kk0,dd0\n", encoding="utf-8")
    from kontr_pr_k40 import istochnik
    log = []
    vu.zapusk("AC01", tmp_path / "out", istochnik=istochnik(), varianty_dir=kart, doc=doc, reestr=doc / "VOROTA_REESTR.csv", prosmotry=tmp_path / "P.csv",
              schitat=lambda v: log.append(v) or rez_sint(T=80), stavka_fn=stavka0)
    p = pd.read_csv(tmp_path / "P.csv")
    assert len(p) == 26 and p["vid"].value_counts().to_dict() == {"bez_bumagi": 17, "sdvig": 8, "butstrap": 1}
    assert len(log) == 2 + 8                                                  # «без бумаги» — по готовым рядам (одна база на определение), не 17 пересчётов
    assert set(p[p.vid == "sdvig"]["chto"]) == set(IMENA_AC01)
    assert (log[2].S1.razryv_otkr.maks_signalov, log[2].S2.razryv_otkr.maks_signalov) == (3, 3)


# ---------- пакет AC01 ----------
def test_paket_i06_ne_izmenilsya(tmp_path):
    paket.postroit(PRAVILA, tmp_path, "I06")
    fajly = sorted(p.name for p in tmp_path.iterdir())
    assert len(fajly) == 15
    for f in fajly:
        assert (tmp_path / f).read_bytes() == (PRAVILA / f).read_bytes(), f


def test_paket_ac01_osnovnoe_ispolnenie_sled_i_povtor(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    paket.postroit(PRAVILA, a, "AC01")
    paket.postroit(PRAVILA, b, "AC01")
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    md = (a / "PAKET_AC01.md").read_text(encoding="utf-8")
    assert "Основное исполнение — следующий бар" in md and "Исполнение: следующий бар" in md
    t = pd.read_csv(a / "PAKET_AC01_1_pokazateli.csv").set_index(["strategiya", "pokazatel"])
    v = pd.read_csv(PRAVILA / "VOROTA_AC01.csv")
    x = v[(v.srez == "osnovnoj") & (v.ispolnenie == SLED)].iloc[0]
    assert t.loc[("S1", "sharpe_izbytochnyj"), "osnovnoj"] == pytest.approx(x["S1_sharpe_izbytochnyj"])          # следующий бар, не закрытие t (0,9208)
    assert t.loc[("S1+S2", "mera"), "osnovnoj"] == pytest.approx(x["mera"]) and t.loc[("S1+S2", "planka"), "osnovnoj"] == 1
    assert t.loc[("S1", "sharpe_izbytochnyj"), "osnovnoj_prezh"] == pytest.approx(x["S1_sharpe_izbytochnyj_prezhnyaya_stavka"])
    assert len(pd.read_csv(a / "PAKET_AC01_5b_sdvig.csv")) == 8 * 2 + 4 * 2


def test_mutant_paket_ac01_na_zakrytii(monkeypatch, tmp_path):
    monkeypatch.setattr(pt, "vnutridnevnoj", lambda kat, vid: False)
    paket.postroit(PRAVILA, tmp_path, "AC01")
    t = pd.read_csv(tmp_path / "PAKET_AC01_1_pokazateli.csv").set_index(["strategiya", "pokazatel"])
    x = pd.read_csv(PRAVILA / "VOROTA_AC01.csv").query("srez == 'osnovnoj' and ispolnenie == 'otkrytie_t1'").iloc[0]
    assert t.loc[("S1", "sharpe_izbytochnyj"), "osnovnoj"] != pytest.approx(x["S1_sharpe_izbytochnyj"])         # на закрытии t — другое число: мутант виден


def test_paket_bez_fajlov_ustoj_2226_pishet_ne_poschitano(tmp_path):
    a = tmp_path / "a"
    a.mkdir()
    paket.postroit(PRAVILA, a, "AC01")
    if not (PRAVILA / "PAKET_AC01_ustoj_2226_sdvig.csv").exists():
        assert "не выполнен" in (a / "PAKET_AC01.md").read_text(encoding="utf-8")
