"""K40e: пакет AL01 (правила AK02 / AL01: `porog_storon`, `ili`, `zapret_korotkih`, `ves`) и готовность точной устойчивости на открытом периоде.
Только синтетика и файлы каталога `pravila/`; открытый период не читается, сценарии ворот на настоящих данных не запускаются."""
import dataclasses
import shutil

import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED, rez_sint, stavka0
from moex_volatility.kontr.pravila import paket, paket_stavka as ps, paket_ustoj_razr as pr, sborka_zagruzka, vorota_ustoj as vu, vorota_ustoj_schet as sc

IMENA = ["porog_dl=2.25", "porog_dl=2.75", "porog_kor=1.75", "porog_kor=2.25", "maks_sig=3", "maks_sig=7", "cel=0.25", "cel=0.75"]


def zagruzit(vid):
    return sborka_zagruzka.zagruzit(PRAVILA / "varianty" / f"{vid}.json")


# ---------- состав сдвигов ----------
def test_sostav_sdvigov_dlya_porog_storon():
    for vid in ("AL01", "AK02"):
        v = zagruzit(vid)
        assert pr.so_storonami(v)
        assert [s[0] for s in pr.spisok_razryva("S1", pr.tablica_sdvigov("S1", v))] == IMENA
        assert [t[0] for t in pr.tablica_dop(v)] == ["ves", "bez_ili"]
    assert not pr.so_storonami(zagruzit("AC01"))
    assert [s[0] for s in pr.spisok_razryva("S1", pr.tablica_sdvigov("S1", zagruzit("AC01")))][:2] == ["maks_sig=3", "maks_sig=7"]     # прежний набор не тронут
    assert pr.tablica_dop(zagruzit("AC01")) == ()
    assert [z for k, _, zz in pr.SDVIGI_STORONY if k == "porog_kor" for z in zz] == [1.75, 2.25]
    assert [z for k, _, zz in (pr.SDVIGI_VES,) for z in zz] == [1.0, 2.2, 3.4]


def test_sdvig_odnoj_storony_ne_menyaet_druguyu():
    v = zagruzit("AL01")
    a = sc.primenit_sdvig(v, "porog_dl", 2.25)
    for s in (a.S1, a.S2):
        assert (s.razryv_otkr.porog_storon.dlinnye, s.razryv_otkr.porog_storon.korotkie) == (2.25, 2.0)
    b = sc.primenit_sdvig(v, "porog_kor", 1.75)
    for s in (b.S1, b.S2):
        assert (s.razryv_otkr.porog_storon.dlinnye, s.razryv_otkr.porog_storon.korotkie) == (2.5, 1.75)
    assert b.S1.razryv_otkr.porog == v.S1.razryv_otkr.porog and b.S1.razryv_otkr.zapret_korotkih and b.S1.ves == v.S1.ves


def test_mutant_sdvig_storony_menyaet_obe(monkeypatch):
    orig = sc.primenit_sdvig

    def kriv(v, put, z):                         # порог одной стороны ставит обе стороны
        r = orig(v, "porog_dl", z)
        return orig(r, "porog_kor", z) if put == "porog_dl" else orig(v, put, z)
    monkeypatch.setattr(sc, "primenit_sdvig", kriv)
    with pytest.raises(AssertionError):
        test_sdvig_odnoj_storony_ne_menyaet_druguyu()


def test_sdvigi_maks_cel_ves_bez_ili():
    v = zagruzit("AL01")
    assert v.S1.razryv_otkr.ili is not None and v.S2.razryv_otkr.ili is None
    c = sc.primenit_sdvig(v, "maks_sig", 3.0)
    assert (c.S1.razryv_otkr.maks_signalov, c.S2.razryv_otkr.maks_signalov) == (3, 3) and isinstance(c.S1.razryv_otkr.maks_signalov, int)
    e = sc.primenit_sdvig(v, "cel", 0.75)
    assert (e.S1.razryv_otkr.cel, e.S2.razryv_otkr.cel) == (0.75, 0.75)
    w = sc.primenit_sdvig(v, "ves", 3.4)
    assert (w.S1.ves.mnozhitel, w.S2.ves.mnozhitel) == (3.4, 3.4)
    i = sc.primenit_sdvig(v, "bez_ili", 1.0)
    assert i.S1.razryv_otkr.ili is None and i.S2 == v.S2 and i.S1.ves == v.S1.ves and i.S1.razryv_otkr.porog_storon == v.S1.razryv_otkr.porog_storon


# ---------- допуск и 26 просмотров ----------
def test_ak02_al01_dopuskayutsya():
    for vid in ("AL01", "AK02"):
        vu.proverit_variant(zagruzit(vid))


def test_nuzhnye_26_na_vid():
    n = vu.nuzhnye(IMENA)
    assert len(n) == 26 and [x[0] for x in n].count("bez_bumagi") == 17 and [x[0] for x in n].count("sdvig") == 8 and n[-1] == ("butstrap", "portfel_S1_S2")


def katalog(tmp_path, sdvig=PRAVILA / "USTOJCHIVOST_AL01_sdvig.csv"):
    kart, doc = tmp_path / "varianty", tmp_path / "doc"
    kart.mkdir(), doc.mkdir()
    shutil.copy(PRAVILA / "varianty" / "AL01.json", kart / "AL01.json")
    shutil.copy(sdvig, doc / "USTOJCHIVOST_AL01_sdvig.csv")
    (doc / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nAL01,t,kk0,dd0\n", encoding="utf-8")
    return kart, doc


def zapusk(tmp_path, schitat):
    from kontr_pr_k40 import istochnik
    kart, doc = katalog(tmp_path)
    vu.zapusk("AL01", tmp_path / "out", istochnik=istochnik(), varianty_dir=kart, doc=doc, reestr=doc / "VOROTA_REESTR.csv", prosmotry=tmp_path / "P.csv",
              schitat=schitat, stavka_fn=stavka0)


def test_zapusk_al01_26_prosmotrov_do_chteniya(tmp_path):
    P, log = tmp_path / "P.csv", []

    def schitat(v):
        assert P.exists() and len(pd.read_csv(P)) == 26, "просмотры должны быть записаны до первого чтения данных"
        log.append(v)
        return rez_sint(T=80)
    zapusk(tmp_path, schitat)
    p = pd.read_csv(P)
    assert len(p) == 26 and p["vid"].value_counts().to_dict() == {"bez_bumagi": 17, "sdvig": 8, "butstrap": 1}
    assert set(p[p.vid == "sdvig"]["chto"]) == set(IMENA) and len(log) == 2 + 8
    d = log[2]                                                   # первый сдвиг: порог длинных 2,25, короткие прежние, вес и `ili` на месте
    assert (d.S1.razryv_otkr.porog_storon.dlinnye, d.S1.razryv_otkr.porog_storon.korotkie) == (2.25, 2.0)
    assert d.S1.ves.mnozhitel == 2.5 and d.S2.ves.mnozhitel == 2.1 and d.S1.razryv_otkr.ili is not None and d.S1.razryv_otkr.zapret_korotkih


def test_mutant_prosmotry_posle_chteniya(monkeypatch, tmp_path):
    monkeypatch.setattr(vu, "zapisat_prosmotry", lambda *a, **k: 0)          # запись просмотров не сделана до чтения
    with pytest.raises(AssertionError):
        test_zapusk_al01_26_prosmotrov_do_chteniya(tmp_path)


def test_povtor_zapuska_ne_dobavlyaet_prosmotrov(tmp_path):
    zapusk(tmp_path, lambda v: rez_sint(T=80))
    pervyj = (tmp_path / "P.csv").read_bytes()
    shutil.rmtree(tmp_path / "varianty"), shutil.rmtree(tmp_path / "doc")
    zapusk(tmp_path, lambda v: rez_sint(T=80))
    assert (tmp_path / "P.csv").read_bytes() == pervyj


# ---------- устойчивость на разработке: формат ----------
def test_ustoj_razrabotki_al01_formaty_i_chislo_strok():
    v = zagruzit("AL01")
    baza, sdvinut = rez_sint(T=300, mu=0.002), rez_sint(seed1=9, seed2=8, T=300, mu=0.002, sdelok=60)
    tabl = pr.schitat("AL01", v, lambda x: sdvinut if x != dataclasses.replace(v, dividendy=True) else baza, stavka0)
    assert len(tabl) == 4
    bb, sd, bs, dop = tabl
    assert len(bb) == 2 * 2 * 18 and len(bs) == 6
    assert len(sd) == 4 * 2 + 8 * 2 and set(sd[sd.bazovoe == 1]["znachenie"]) == {2.5, 2.0, 5, 0.5}
    assert len(dop) == 2 * 2 + 4 * 2 and set(dop[dop.bazovoe == 1]["znachenie"]) == {2.5, 0.0}
    assert set(sd["parametr"].str.extract(r"\((\w+)\)")[0]) == {"porog_dl", "porog_kor", "maks_sig", "cel"}
    assert {"b_S1", "e_S1", "b_S2", "e_S2"} <= set(sd.columns)
    assert len(sc.spisok_sdvigov(PRAVILA / "USTOJCHIVOST_AL01_sdvig.csv")) == 8        # в ворота идёт файл без `dop`


def test_fajly_al01_na_razrabotke_ravny_krug34():
    k = pd.read_csv(PRAVILA / "KRUG_34.csv")
    k = k[k["variant"] == "AL01"].set_index("ispolnenie")
    for imya in ("sdvig", "dop"):
        sd = pd.read_csv(PRAVILA / f"USTOJCHIVOST_AL01_{imya}.csv")
        for e in k.index:
            b = sd[(sd.bazovoe == 1) & (sd.ispolnenie == e)].iloc[0]
            assert b["sharpe_S1"] == pytest.approx(k.loc[e, "S1_sharpe_izbytochnyj"], abs=1e-8) and b["sharpe_S2"] == pytest.approx(k.loc[e, "S2_sharpe_izbytochnyj"], abs=1e-8)


# ---------- пакет ----------
def test_paket_al01_povtor_pobajtno_i_shirina(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir(), b.mkdir()
    paket.postroit(PRAVILA, a, "AL01")
    paket.postroit(PRAVILA, b, "AL01")
    assert {p.name: p.read_bytes() for p in a.iterdir()} == {p.name: p.read_bytes() for p in b.iterdir()}
    assert "PAKET_AL01_5d_dop.csv" in {p.name for p in a.iterdir()}
    md = (a / "PAKET_AL01.md").read_text(encoding="utf-8")
    paket.proverit_shirinu(md)
    vnutri = False
    for s in md.splitlines():                                   # ширина таблиц ≤ 60 (в блоках кода)
        vnutri = not vnutri if s.startswith("```") else vnutri
        assert not vnutri or len(s) <= 60, s
    assert "Основное исполнение — следующий бар" in md and "Сдвигов на один шаг: 8" in md and "Сдвиги меняют обе стратегии" in md


def test_paket_ustarevshih_ne_izmenilis(tmp_path):
    for vid in ("I06", "AC01", "AF05"):
        a = tmp_path / vid
        a.mkdir()
        paket.postroit(PRAVILA, a, vid)
        for p in a.iterdir():
            assert p.read_bytes() == (PRAVILA / p.name).read_bytes(), p.name
        assert not (a / f"PAKET_{vid}_5d_dop.csv").exists()


def test_popravka_n_iz_istochnikov(monkeypatch, tmp_path):
    """N поправки — открытия + просмотры устойчивости из `PROSMOTRY.csv`: подменим чтения — N сдвинется."""
    for chteniya in (0, 26):
        monkeypatch.setattr(ps, "prosmotry", lambda kat, vid, c=chteniya: c)
        paket.postroit(PRAVILA, tmp_path, "AL01")
        t = pd.read_csv(tmp_path / "PAKET_AL01_7b_popravka.csv")
        assert (t["n_prosmotrov"] == chteniya).all() and (t["n_popravki"] == t["n_otkrytij"] + chteniya).all()
    assert (t["n_otkrytij"] == 74).all() and (t["n_popytok"] == 1086).all()


def test_mutant_n_popravki_zashito(monkeypatch, tmp_path):
    monkeypatch.setattr(ps, "n_popravki", lambda otk, ch: 74)           # N зашито
    with pytest.raises(AssertionError):
        test_popravka_n_iz_istochnikov(monkeypatch, tmp_path)
