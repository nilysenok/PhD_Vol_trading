"""K28, G10: сценарий ворот (`vorota.zapusk`) на синтетике (10-минутные бары в памяти, подменный источник без файлов ворот и реестра) и круг (`krug.schitat_kartochku`) с блоками `nochnoj` и
`razryv_otkr` дают те же числа, что прямой расчёт `schitat_variant` тем же кодом (оба определения, оба исполнения, S1 `z` + S2 `polosa`). Выплаты — таблица тестов (3 руб. раз в 25 дней у всех бумаг).
Настоящие данные ворот не читаются, настоящий реестр не трогается."""
import dataclasses
import functools
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import kontr_pr_k28 as K
import kontr_pr_sint as S
from moex_volatility.kontr.pravila import krug, pokazateli_schet as ps, variant, vorota

VID = "kk28"
SLUCHAI = {
    "nochnoj": (K.nj(okno=10, porog=1.0, vyhod="bar", vyhod_vremya="10:40"), K.nj("polosa", okno=10, porog=1.0, vyhod="bar", vyhod_vremya="10:40"), {}),
    "razryv_otkr": (K.ro(okno=10, porog=1.0, cel=0.5), K.ro("polosa", okno=10, porog=1.0, cel=0.5, vyhod_vremya="11:50"),
                    {"rynok": {"rezhim": "vyshe", "tf": "1d", "okno": 20}}),
}


@functools.lru_cache(maxsize=None)
def bary12(seed, sigma=0.003):
    """10-минутные бары основной сессии (12 в день) с 02.06.2014 по 03.02.2026: разрыв на открытии σ = 1,2 %, внутри дня σ = sigma (случайное блуждание)."""
    dni = pd.bdate_range("2014-06-02", "2026-02-03")
    rng = np.random.default_rng(seed)
    g = rng.normal(0, 0.0005, (len(dni), 12))
    g[:, 0] = rng.normal(0, 0.012, len(dni))
    e = rng.normal(0, sigma, (len(dni), 12))
    lc = np.log(100.0) + np.cumsum((g + e).ravel())
    lo = lc - e.ravel()
    o, c = np.exp(lo), np.exp(lc)
    h, l = np.maximum(o, c) * np.exp(np.abs(rng.normal(0, 0.001, o.size))), np.minimum(o, c) * np.exp(-np.abs(rng.normal(0, 0.001, o.size)))
    t = (dni.values[:, None] + (590 + 10 * np.arange(12)).astype("timedelta64[m]")).ravel()
    return pd.DataFrame({"datetime": t, "open": o, "high": h, "low": l, "close": c, "volume": 1e6, "sessiya": "osnovnaya"})


BARY = {t: bary12(i) for i, t in enumerate(variant.BUMAGI)}
IND = bary12(99, 0.0015)


def sobytiya():
    dni = pd.bdate_range("2014-06-02", "2026-02-03")
    return {t: [(np.datetime64(dni[i], "D"), 3.0) for i in range(300, 2900, 25)] for t in variant.BUMAGI}


def kartochka(sluchaj):
    r1, r2, fil = sluchaj
    imya = "nochnoj" if "vyhod" in r1 else "razryv_otkr"
    d = {"tf_signala": "10m", "tf_vhoda": "10m", "napravleniya": "dlinnye" if imya == "nochnoj" else "obe", "vyhod": {"srednyaya": {"tip": "net"}}, **fil}
    return {"S1": {**d, imya: r1}, "S2": {**d, imya: r2}, "den": "osnovnaya"}


def ist_pryamoj():
    return krug.istochnik(lambda tf: BARY, lambda tf: IND, sobytiya_tablica=sobytiya())


@pytest.mark.parametrize("imya", sorted(SLUCHAI))
def test_vorota_na_sinteticheskih_dannyh_dayut_chisla_pryamogo_rascheta(tmp_path, imya):
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, **kartochka(SLUCHAI[imya])}), encoding="utf-8")
    istochnik = SimpleNamespace(vydat_token=lambda vid, zamok=None: "tok", TOKEN_ENV="KONTR_K28_PROBA", zagruzit=lambda tf, chast: BARY,
                                zagruzit_indeks=lambda tf, chast: IND, verify_put=lambda vid: None, sha_koda=lambda: "", sha_dannyh=lambda: "")
    out = tmp_path / "out"
    rez = vorota.zapusk(VID, out, istochnik=istochnik, varianty_dir=var, stavka_fn=S.stavka_const, sobytiya_tablica=sobytiya())
    v = variant.zagruzit(var / f"{VID}.json")
    assert set(rez) == {0, 1}
    for suf, div in (("", True), ("_bezdiv", False)):
        pryamo = ps.schitat_variant(ist_pryamoj(), dataclasses.replace(v, dividendy=div), ps.VOROTA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
        t = pd.read_csv(out / f"VOROTA_{VID}{suf}.csv")
        t = t[t["srez"] == "osnovnoj"]
        for e, isp in ((0, "zakrytie_t"), (1, "otkrytie_t1")):
            r = t[t["ispolnenie"] == isp].iloc[0]
            for sid in ("S1", "S2"):
                assert r[f"{sid}_sharpe_izbytochnyj"] == pytest.approx(getattr(pryamo[e], sid).shest["sharpe_izbytochnyj"], rel=1e-8)
                assert r[f"sdelok_vsego_{sid}"] == len(getattr(pryamo[e], sid).sdelki) > 5


@pytest.mark.parametrize("imya", sorted(SLUCHAI))
def test_krug_schitaet_vnutridnevnye_bloki_tem_zhe_kodom(tmp_path, imya):
    var = tmp_path / "var"
    var.mkdir()
    (var / f"{VID}.json").write_text(json.dumps({"id": VID, **kartochka(SLUCHAI[imya]), "dividendy": True}), encoding="utf-8")
    (var / "KARTOCHKA_9.json").write_text(json.dumps({"karta": 9, "varianty": [VID], "opredelenie": "s_dividendami", "shkala": "kalendarnaya"}), encoding="utf-8")
    ist = ist_pryamoj()
    (v, rez), = krug.schitat_kartochku(9, var, tmp_path / "o", ist=ist, stavka_fn=S.stavka_const, log=lambda *a: None)
    pryamo = ps.schitat_variant(ist, v, ps.RAZRABOTKA, S.stavka_const, es=(0, 1), shkala="kalendarnaya")
    for e in (0, 1):
        for sid in ("S1", "S2"):
            assert getattr(rez[e], sid).shest["sharpe_izbytochnyj"] == pytest.approx(getattr(pryamo[e], sid).shest["sharpe_izbytochnyj"], rel=1e-9)
            assert getattr(rez[e], sid).sdelki.shape[0] > 10
    t = pd.read_csv(tmp_path / "o" / "KRUG_9.csv")
    assert len(t) == 2 and (t["hesh_varianta"] == variant.hesh(dataclasses.replace(v, dividendy=True))[:16]).all()
