"""K32a: ворота и `vorota_stavka` на синтетике — столбцы «прежняя ставка» (при равных рядах равны основным), отказ при несовпадении с прежним числом,
реестр просмотров до чтения, мутанты. Только временные каталоги; открытый период и сеть не читаются."""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr.pravila import krug, para, pokazateli, pokazateli_schet as ps, srezy, stavka_klyuchevaya as sk, variant
from moex_volatility.kontr.pravila import vorota_stavka as vs

IMYA = lambda x: para.IMYA[x]


def ryad_const(kr):
    return lambda daty: (np.full(len(daty), kr / 365.0), np.full(len(daty), kr))


def rez_sint(stavka_fn, seed=1, mu=0.0004):
    """{e: Rezultat} на придуманных рядах 2022-01-03 … 2026-02-03 (календарная шкала, сделок нет); ставка — из `stavka_fn`."""
    rng = np.random.default_rng(seed)
    dni = pd.bdate_range("2022-01-03", "2026-02-03").values.astype("datetime64[D]")
    T = len(dni)
    ry = {t: {"dni": dni, "net": rng.normal(mu, 0.01, T), "q": np.full(T, 0.5), "poz": np.full(T, 0.5)} for t in variant.BUMAGI}
    kal = (pd.Timestamp("2022-01-01"), pd.Timestamp("2026-02-03"))
    let = pokazateli.let_perioda(*kal)
    port, met = pokazateli.portfel_ryadov(ry, tuple(variant.BUMAGI), stavka_fn, let)
    nol = {t: np.zeros((0, 4)) for t in variant.BUMAGI}
    vh = {t: np.array([], dtype="datetime64[D]") for t in variant.BUMAGI}
    rs = ps.RezStr(port, met, pokazateli.shest(port, met, let), np.zeros((0, 4)), nol, tuple(variant.BUMAGI), ry, 1, vh)
    gody = {s: pokazateli.po_godam(port, kal) for s in ("S1", "S2")}
    return {e: ps.Rezultat(e, "синтетика", rs, rs, 1.0, gody, "kalendarnaya", kal, let) for e in (0, 1)}


KARTA = {"id": "T1", "dividendy": True, "den": "osnovnaya",
         **{s: {"tf_signala": "1d", "tf_vhoda": "1d", "sessii": "osnovnaya", "napravleniya": "dlinnye",
                "vhod": {"okno": 50, "porog": 2.0, "razvorot": False, "baza": "otnositelno_indeksa"},
                "trend": {"rezhim": "po_trendu", "tf": "1d", "okno": 200, "naklon": False},
                "rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 200},
                "vyhod": {"srednyaya": {"tip": "z", "z": 0.5}, "atr_okno": 14, "pauza": 0, "max_bar": 5},
                "parametry": {"rezhim": "postoyannye"}} for s in ("S1", "S2")}}


def kuhnya(tmp_path, seed_fajla=1, kr_prezh=0.10):
    """Каталог с «прежними» файлами открытия, записанными писателем ворот из результата на прежнем ряде; `seed_fajla` ≠ 1 — другой ряд (расхождение)."""
    kart = tmp_path / "varianty"
    kart.mkdir()
    (kart / "T1.json").write_text(json.dumps(KARTA), encoding="utf-8")
    doc = tmp_path / "doc"
    doc.mkdir()
    (doc / "VOROTA_REESTR.csv").write_text("variant,vremya,sha_koda,sha_dannyh\nT1,2026-12-05T00:00:00+0300,kk0,dd0\n", encoding="utf-8")
    for suf in ("", "_bezdiv"):
        rez = rez_sint(ryad_const(kr_prezh), seed=seed_fajla)
        vv = variant.iz_slovarya(KARTA)
        a, b, c = srezy.tablicy(vv, rez)
        krug.zapisat(doc, f"VOROTA_T1{suf}", a, b, c, srezy.kolonki_vorot())
    ist = SimpleNamespace(sha_dannyh=lambda: "dd0", sha_koda=lambda: "kk1", TOKEN_ENV="KONTR_VOROTA_TOKEN")
    return dict(istochnik=ist, varianty_dir=kart, doc=doc, reestr=doc / "VOROTA_REESTR.csv", prosmotry=tmp_path / "PROSMOTRY.csv", out=tmp_path / "out")


def zapustit(k, kr_osn, kr_prezh, log=None, **kw):
    def schitat(v, stavka_fn, shkala):
        if log is not None:
            if not log:
                assert k["prosmotry"].exists() and len(pd.read_csv(k["prosmotry"])) == 1, "реестр просмотров не записан до чтения"
            log.append(shkala)
        assert shkala == "kalendarnaya"
        return rez_sint(stavka_fn)
    return vs.zapusk(k["out"], istochnik=k["istochnik"], varianty_dir=k["varianty_dir"], doc=k["doc"], reestr=k["reestr"], prosmotry=k["prosmotry"],
                     schitat=schitat, stavka_o=ryad_const(kr_osn), stavka_p=ryad_const(kr_prezh), **kw)


# ---------- (4) при равных рядах столбцы равны ----------
def test_ravnye_ryady_stolbcy_ravny(tmp_path):
    k = kuhnya(tmp_path)
    stroki = zapustit(k, 0.10, 0.10)
    df = pd.read_csv(k["out"] / "VOROTA_STAVKA.csv")
    assert list(df.columns) == vs.KOLONKI
    assert len(df) == len(stroki) == 2 * 2 * 7                  # 2 определения × 2 исполнения × (osn, 2022_2025, 4 года, 2026)
    assert set(df["period"].astype(str)) == {"osn", "2022_2025", "2022", "2023", "2024", "2025", "2026_yanv_fevr"}
    for c in vs.K6:
        a, b = df[c].astype(float), df[c + sk.SUFFIKS].astype(float)
        assert ((a == b) | (a.isna() & b.isna())).all(), c


def test_raznye_ryady_stolbcy_razlichayutsya(tmp_path):
    k = kuhnya(tmp_path, kr_prezh=0.0)
    zapustit(k, 0.30, 0.0)                                        # основной ряд 30 %, прежний 0: Шарп избыточный ниже на основном
    df = pd.read_csv(k["out"] / "VOROTA_STAVKA.csv")
    osn = df[df["period"] == "osn"]
    assert (osn["S1_sharpe_izbytochnyj"] < osn["S1_sharpe_izbytochnyj" + sk.SUFFIKS]).all()


def proverit_stolbcy_vorot():
    """Столбцы `…_prezhnyaya_stavka` в таблице ворот: из строк на прежнем ряде, по ключу (вариант, исполнение, срез)."""
    vv = variant.iz_slovarya(KARTA)
    a, p =srezy.tablicy(vv, rez_sint(ryad_const(0.10)))[0], srezy.tablicy(vv, rez_sint(ryad_const(0.10)))[0]
    sk.dobavit_prezhnyuyu(a, p)
    for x in a:
        for c in sk.KOLONKI_PREZHNEJ:
            y, z = x[c], x[c + sk.SUFFIKS]
            assert y == z or (y != y and z != z) or (y is None and z is None), (c, y, z)
    b = srezy.tablicy(vv, rez_sint(ryad_const(0.30)))[0]
    sk.dobavit_prezhnyuyu(b, srezy.tablicy(vv, rez_sint(ryad_const(0.10)))[0])
    assert b[0]["S1_sharpe_izbytochnyj"] < b[0]["S1_sharpe_izbytochnyj" + sk.SUFFIKS]        # основной ряд 30 % > прежний 10 % → Шарп ниже


def test_stolbcy_vorot():
    proverit_stolbcy_vorot()


def test_mutant_stolbcy_perepleteny():
    """Мутант: столбец «прежняя» берётся из основного ряда — проверка «ниже при более высокой ставке» падает."""
    vv = variant.iz_slovarya(KARTA)
    b = srezy.tablicy(vv, rez_sint(ryad_const(0.30)))[0]
    sk.dobavit_prezhnyuyu(b, srezy.tablicy(vv, rez_sint(ryad_const(0.30)))[0])
    with pytest.raises(AssertionError):
        assert b[0]["S1_sharpe_izbytochnyj"] < b[0]["S1_sharpe_izbytochnyj" + sk.SUFFIKS]


# ---------- (5) отказ при несовпадении с прежним числом ----------
def proverit_otkaz(tmp_path):
    k = kuhnya(tmp_path, seed_fajla=2)                              # в файле открытия — другой ряд, чем считает код: число не совпало
    try:
        zapustit(k, 0.10, 0.10)
    except vs.Otkaz as e:
        assert "сверка" in str(e)
    else:
        raise AssertionError("несовпадение с прежним числом не вызвало отказа")
    assert not (k["out"] / "VOROTA_STAVKA.csv").exists()


def test_otkaz_pri_nesovpadenii(tmp_path):
    proverit_otkaz(tmp_path)


def test_mutant_sverka_otklyuchena(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "sverit", lambda stroki, doc: ([], len(stroki)))
    with pytest.raises(AssertionError):
        proverit_otkaz(tmp_path)


def test_sverka_nahodit_raznicu_v_planke_i_godu(tmp_path):
    k = kuhnya(tmp_path)
    zapustit(k, 0.10, 0.10)
    ok = pd.read_csv(k["out"] / "VOROTA_STAVKA.csv").to_dict("records")
    bad, n = vs.sverit(ok, k["doc"])
    assert bad == [] and n == len(ok)
    for pole, period in (("planka_prezhnyaya_stavka", "osn"), ("mera_prezhnyaya_stavka", "2022_2025"),
                         ("S2_sharpe_izbytochnyj_prezhnyaya_stavka", "2023"), ("S1_sharpe_izbytochnyj_prezhnyaya_stavka", "2026_yanv_fevr")):
        isp = [dict(r) for r in ok]
        r = next(x for x in isp if str(x["period"]) == period)
        r[pole] = r[pole] + 1.0
        bad, _ = vs.sverit(isp, k["doc"])
        assert len(bad) == 1 and pole.replace(sk.SUFFIKS, "") in bad[0], (pole, bad)


# ---------- реестр просмотров до чтения, повтор ----------
def test_prosmotry_do_chteniya_i_povtor(tmp_path):
    k = kuhnya(tmp_path)
    log = []
    zapustit(k, 0.10, 0.10, log=log)
    p = pd.read_csv(k["prosmotry"])
    assert len(p) == 1 and p.iloc[0]["vid"] == vs.VID and p.iloc[0]["variant"] == "T1" and len(log) == 4      # 2 определения × 2 ряда
    zapustit(k, 0.10, 0.10)
    assert len(pd.read_csv(k["prosmotry"])) == 1                      # повтор того же чтения строк не добавляет
    zapustit(k, 0.10, 0.10, povtor=1)
    assert len(pd.read_csv(k["prosmotry"])) == 2                      # повторное чтение — новая строка


def test_otkaz_variant_ne_otkryt(tmp_path):
    k = kuhnya(tmp_path)
    with pytest.raises(vs.Otkaz):
        zapustit(k, 0.10, 0.10, ids=["T9"])
    k["istochnik"].sha_dannyh = lambda: "другой"
    with pytest.raises(vs.Otkaz):
        zapustit(k, 0.10, 0.10)
    assert not k["prosmotry"].exists()                                  # отказ до записи просмотров и до чтения
