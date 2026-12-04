"""K6, медленные проверки на реальных данных: KONTR_SLOW=1. Нужен построенный куб `moex_volatility/kontr/out/kub/k6_2026-12-04`
(`python3 -m moex_volatility.kontr.chestnyj.kub --out ...`) и его разбор (`razbor`)."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moex_volatility.kontr import a_tablicy, dannye, pozicii_a, run_a
from moex_volatility.kontr.chestnyj import dvizhok, otbor_kuba as otbor, portfel_e, razbor_otbor as ro, sverka_kuba, yakor_k6 as yakor
from moex_volatility.kontr.chestnyj.kub_chtenie import Kub

KUB = Path(__file__).resolve().parents[1] / "moex_volatility" / "kontr" / "out" / "kub" / "k6_2026-12-04"
pytestmark = pytest.mark.skipif(os.environ.get("KONTR_SLOW") != "1", reason="медленный тест: KONTR_SLOW=1")


@pytest.fixture(scope="module")
def yakorya(tmp_path_factory):
    from moex_volatility.kontr import run_a_itog
    p = tmp_path_factory.mktemp("yakor") / "o"
    assert run_a_itog.main(["--out", str(p)]) == 0
    return p


@pytest.fixture(scope="module")
def kub():
    if not (KUB / "MANIFEST.json").exists():
        pytest.skip("куб не построен")
    pozicii_a.zagruzit_kod()
    return Kub(KUB)


def test_yakor_272_iz_272(yakorya):
    ok, vsego, bad = yakor.proverit(yakorya, log=lambda *_: None)
    assert (ok, vsego) == (272, 272), bad[:5]


def test_yakor_lovit_isporchennyj_golos(yakorya, monkeypatch):
    """Мутант: голосование без порога «средний |pos| > 0,5» (просто sign(Σ)) — якорь обязан увидеть расхождение хотя бы в одной клетке."""
    monkeypatch.setattr(dvizhok, "golos", lambda st: np.sign(np.sum(np.asarray(st, float), axis=0)))
    ok, vsego, _ = yakor.proverit(yakorya, bumagi=["SBER", "LKOH"], log=lambda *_: None)
    assert ok < vsego


def test_sverka_kuba_20_iz_20_dvumya_zernami(kub):
    for zerno in (20261204, 7):
        ok, vsego, tekst = sverka_kuba.sverit(KUB, zerno)
        assert ok == vsego == 40, tekst


def test_manifest_i_granica_dat(kub):
    m = kub.m
    assert m["sha256_cen"] == dannye.CENY_SHA256 and m["granica_dat"] == "date < 2026-03-02"
    assert m["k_komb"] == {"S1": 69984, "S2": 23328} and m["setki"]["S1"] == {"signal": 27, "risk": 108, "ispolnenie": 24}
    for t in kub.bumagi():
        assert kub.ceny(t)["dates"].max() < dannye.GRANITSA


def test_otbor_po_kubu_ravnyj_A2_PARAMETRY(kub, yakorya):
    for v in ("pech", "chest"):
        kl = otbor.klejka(kub, v, 0, 0, bumagi=["SBER", "LKOH", "IRAO", "VTBR"])
        r = ro.sravnit_s_a2(kl, yakorya / "A2_PARAMETRY.csv", v)
        assert r["kletok"] == 32 and r["poryadok_top10"] == 32 and r["rezerv"] == 32, r


def test_portfel_e_ravno_a_tablicy_dlya_zakrytiya_d(kub, yakorya):
    per = portfel_e.Period(kub)
    kod = pd.read_parquet(yakorya / "positions_kak_napechatano.parquet")
    poz = {s: {t: g.sort_values("date")["position"].values for t, g in kod[kod.strategy == s].groupby("ticker")} for s in ("S1", "S2")}
    mine = portfel_e.pokazateli_klejki(per, poz, 0)
    rf, kr, _, _ = run_a._stavka_dlya_kod(pd.DatetimeIndex(sorted(kod["date"].unique())))
    ref = a_tablicy.znacheniya(kod, rf, kr)
    for (s, k), v in mine.items():
        r = ref[(s, k)] * (-1 if k == "prosadka_pct" else 1)
        # в parquet daily_gross_return округлён до 8 знаков, мой расчёт идёт от цен: расхождение порядка 1e-8
        assert v == pytest.approx(r, rel=1e-6, abs=1e-6), (s, k)


@pytest.mark.parametrize("sid,zerno", (("S1", 1), ("S2", 2)))
def test_r3_nezavisimyj_pereschet_iz_dvizhka(kub, sid, zerno):
    """Для случайных комбинаций сетки: показатели из позиций движка (не из куба) равны записанным в r3_*.npy при трёх исполнениях."""
    if not (KUB / f"r3_{sid}_e0.npy").exists():
        pytest.skip("R3 не посчитан")
    per = portfel_e.Period(kub)
    ceny = dannye.zagruzit_ceny()
    sg, rg, eg = dvizhok.seti(sid)
    rng = np.random.default_rng(zerno)
    for k in rng.integers(0, len(sg) * len(rg) * len(eg), 2):
        i, j, ie = dvizhok.razlozhit(sid, int(k))
        plist = []
        for t in per.bumagi:
            a = dvizhok.massivy(t, ceny)
            plist.append(dvizhok.pozicija_odnoj(sid, a, sg[i], rg[j], eg[ie])[per.a[t]:per.b[t]])
        for e in range(3):
            v = portfel_e.pokazateli_kombinacii(per, plist, e)[0]
            assert np.allclose(v, np.load(KUB / f"r3_{sid}_e{e}.npy")[k], rtol=1e-9, atol=1e-9), (sid, int(k), e)
