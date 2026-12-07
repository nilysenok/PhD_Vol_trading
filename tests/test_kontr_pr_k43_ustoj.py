"""K43: сдвиги S2 (предмет пакета — S2) — список ровно из восьми, применение к одной S2, таблица разработки, сводка точной устойчивости на синтетике, сценарий ворот для AF05 (синтетика).
Открытый период не читается; ворота на настоящих данных не запускаются."""
import shutil
from types import SimpleNamespace

import pandas as pd
import pytest

from kontr_pr_k40 import PRAVILA, SLED, ZAKR, istochnik, rez_sint, stavka0
from moex_volatility.kontr.pravila import paket_ustoj2226 as u26, paket_ustoj as pu, paket_ustoj_razr as pr, sborka_zagruzka, vorota_ustoj as vu, vorota_ustoj_schet as sc

IMENA_AF05 = ["porog@S2=1.5", "porog@S2=2.5", "okno@S2=10", "okno@S2=60", "cel@S2=0.25", "cel@S2=0.75", "maks_sig@S2=3", "maks_sig@S2=7"]


def af05():
    return sborka_zagruzka.zagruzit(PRAVILA / "varianty" / "AF05.json")


# ---------- список и применение ----------
def test_spisok_sdvigov_af05_rovno_vosem():
    s = pr.spisok_razryva("S2")
    assert [x[0] for x in s] == IMENA_AF05 and len(s) == 8
    assert [x[0] for x in sc.spisok_sdvigov(PRAVILA / "USTOJCHIVOST_AF05_sdvig.csv")] == IMENA_AF05      # файл разработки задаёт список для ворот
    assert len(vu.nuzhnye(IMENA_AF05)) == 17 + 8 + 1                                                    # ожидается 26 строк `PROSMOTRY.csv`
    assert [x[0] for x in pr.spisok_razryva()] != IMENA_AF05                                            # предмет S1 — прежний список карточки 25 (мутант: единый список)


def test_sdvigi_af05_menyayut_tolko_s2():
    v = af05()
    for put, znach, pole in (("porog@S2", 1.5, "porog"), ("okno@S2", 10.0, "okno"), ("cel@S2", 0.25, "cel"), ("maks_sig@S2", 7.0, "maks_signalov")):
        a = sc.primenit_sdvig(v, put, znach)
        assert getattr(a.S2.razryv_otkr, pole) == znach and a.S1 == v.S1, put
        assert getattr(v.S2.razryv_otkr, pole) != znach
    assert isinstance(sc.primenit_sdvig(v, "okno@S2", 10.0).S2.razryv_otkr.okno, int)


def test_mutant_sdvig_okna_v_obeih_strategiyah(monkeypatch):
    orig = sc.primenit_sdvig
    monkeypatch.setattr(sc, "primenit_sdvig", lambda v, put, z: orig(v, put.partition("@")[0], z))        # суффикс @S2 потерян
    with pytest.raises(AssertionError):
        test_sdvigi_af05_menyayut_tolko_s2()


def test_bazovye_znacheniya_s2():
    assert pr.bazovye(af05(), "S2") == {"porog@S2": 2.0, "okno@S2": 20, "cel@S2": 0.5, "maks_sig@S2": 5}


# ---------- таблица разработки: итог по S2 ----------
def _sd8():
    """Синтетика: S1 везде плох (0,2), S2 хорош (Шарп 0,8, 60 сделок) у первых трёх сдвигов; у остальных — плох."""
    sd = []
    for e in (ZAKR, SLED):
        sd.append({"variant": "T", "sdvig": "baza", "parametr": "", "znachenie": float("nan"), "bazovoe": 1, "ispolnenie": e, "sharpe_izbytochnyj_S1": 0.2,
                   "sharpe_izbytochnyj_S2": 0.9, "sdelok_S1": 80, "sdelok_S2": 80, "min4": 0.2})
        for i, (imya, put, z) in enumerate(pr.spisok_razryva("S2")):
            sd.append({"variant": "T", "sdvig": imya, "parametr": put, "znachenie": z, "bazovoe": 0, "ispolnenie": e, "sharpe_izbytochnyj_S1": 0.2,
                       "sharpe_izbytochnyj_S2": 0.8 if i < 3 else 0.1, "sdelok_S1": 80, "sdelok_S2": 60, "min4": 0.1})
    return sd


def _bez8(x=0.6):
    return {k: {(e, s): x for e in (ZAKR, SLED) for s in ("S1", "S2")} for k in ["baza"] + IMENA_AF05}


def test_tablica_razrabotki_itog_po_s2():
    t = pr.tablica_sdvig(_sd8(), pr.bazovye(af05(), "S2"), _bez8(), "S2")
    assert list(t.parametr.unique()) == ["порог S2 (porog@S2)", "окно S2 (okno@S2)", "цель S2 (cel@S2)", "число сигналов в день S2 (maks_sig@S2)"]
    z = t[(t.ispolnenie == SLED) & (t.bazovoe == 0)]
    assert len(z) == 8 and z.b_S2.sum() == 3 and z.b_S1.sum() == 0
    assert (t.b_vypolneno == t.b_S2).all() and t.b_vypolneno.sum() == 2 * 3 + 4 * 2                 # итог — по S2 (б) в обеих строках значения; базовые строки: 4 параметра × 2 исп.
    md, _ = pu._sdvig_s2(SimpleNamespace(vid="T"), t)
    assert any("(б) сохраняют 3 из 8" in s and "(б) и (е) вместе — 3 из 8" in s for s in md)


def test_mutant_usloviya_s2_chitayutsya_po_s1(monkeypatch):
    orig = pr._prover
    monkeypatch.setattr(pr, "_prover", lambda r, bez, s: {k.replace("S1", s): x for k, x in orig(r, bez, "S1").items()})      # условия S2 берутся у S1
    with pytest.raises(AssertionError):
        test_tablica_razrabotki_itog_po_s2()


# ---------- точная устойчивость: сводка на синтетике ----------
def _kat_2226(tmp_path, menyaet_s1=False):
    """Три csv `PAKET_T_ustoj_2226_*` из общих функций счёта на синтетике: сдвиг меняет только S2 (зерно S2 зависит от параметров), S1 — прежняя."""
    v = af05()
    base = rez_sint(seed1=1, seed2=2, T=300, mu=0.002)

    def schitat(x):
        r = x.S2.razryv_otkr
        return rez_sint(seed1=(1 + r.okno if menyaet_s1 and r.okno != 20 else 1), seed2=3 + r.okno + int(r.cel * 100) + r.maks_signalov, T=300, mu=0.002)
    bb = sc.bez_bumagi("T", "s_dividendami", base, stavka0)
    sd = sc.sdvigi("T", schitat, v, pr.spisok_razryva("S2"), base)
    bs = sc.butstrap("T", "s_dividendami", base, n=50)
    vu.zapisat(tmp_path, "T", bb, sd, bs, "k", "d")
    return SimpleNamespace(kat=tmp_path, vid="T", isp=SLED, predmet="S2", csv=lambda n: pd.read_csv(tmp_path / f"{n}.csv"))


def test_svodka_2226_s2(tmp_path):
    D = _kat_2226(tmp_path)
    md, c = u26.svodka(D)
    t = "\n".join(md)
    assert "Предмет — S2; все 8 сдвигов меняют только S2" in t and "из 8" in t
    s = c[c.chast == "sdvig_sled"]
    assert len(s) == 9 and (s.menyaet_S1 == 0).all()
    assert set(s.sdvig) == {"baza", *IMENA_AF05}


def test_mutant_sdvig_menyayushchij_s1_otkazyvaet(tmp_path):
    D = _kat_2226(tmp_path, menyaet_s1=True)
    with pytest.raises(ValueError, match="изменил S1"):
        u26.svodka(D)


# ---------- сценарий ворот на AF05 (синтетика) ----------
def test_zapusk_af05_chislo_chtenij_i_sdvigi(tmp_path):
    kart = tmp_path / "varianty"
    kart.mkdir()
    shutil.copy(PRAVILA / "varianty" / "AF05.json", kart / "AF05.json")
    doc = tmp_path / "doc"
    doc.mkdir()
    shutil.copy(PRAVILA / "USTOJCHIVOST_AF05_sdvig.csv", doc / "USTOJCHIVOST_AF05_sdvig.csv")
    (doc / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nAF05,t,kk0,dd0\n", encoding="utf-8")
    log = []
    vu.zapusk("AF05", tmp_path / "out", istochnik=istochnik(), varianty_dir=kart, doc=doc, reestr=doc / "VOROTA_REESTR.csv", prosmotry=tmp_path / "P.csv",
              schitat=lambda v: log.append(v) or rez_sint(T=80), stavka_fn=stavka0)
    p = pd.read_csv(tmp_path / "P.csv")
    assert len(p) == 26 and p["vid"].value_counts().to_dict() == {"bez_bumagi": 17, "sdvig": 8, "butstrap": 1}
    assert set(p[p.vid == "sdvig"]["chto"]) == set(IMENA_AF05) and len(log) == 2 + 8
    okno = [(x.S1.razryv_otkr.okno, x.S2.razryv_otkr.okno) for x in log[2:]]
    assert (10, 10) not in okno and (20, 10) in okno and (20, 60) in okno                       # окно сдвигается у S2, S1 остаётся 20
    assert all(isinstance(x[1], int) for x in okno)
