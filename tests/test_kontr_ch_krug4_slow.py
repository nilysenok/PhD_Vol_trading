"""K10, медленная проверка на настоящем кубе: KONTR_SLOW=1 (куб K6 нужен; секунды, один процесс).

Сверка кода круга 4 с кодом круга 3: «50 лучших» из `krug4_vybor` совпадает с X06/X07 (`krug3_vybor.polnaya_top`) по набору и порядку; наборы Y01–Y04 — префиксы одного ранжирования;
Y05 — 700 (S1) и 233 (S2); Y08 — общий набор, равный ручному среднему Шарпов 17 бумаг; Y10 — все допущенные имеют экспозицию окна > 5 %.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from moex_volatility.kontr.chestnyj import krug2_vybor as kv2, krug3_vybor as kv3, krug4_vybor as v4, krug_okno as ko
from moex_volatility.kontr.chestnyj.kub_chtenie import Kub

KUB = Path(__file__).resolve().parents[1] / "moex_volatility" / "kontr" / "out" / "kub" / "k6_2026-12-04"
pytestmark = pytest.mark.skipif(os.environ.get("KONTR_SLOW") != "1" or not KUB.exists(), reason="медленный тест: KONTR_SLOW=1 и куб K6")
RASH = ("rash",)


@pytest.fixture(scope="module")
def kub():
    return Kub(KUB)


def kletki(kub):
    return [(sid, t, g, e) for sid in ("S1", "S2") for t in (kub.bumagi()[0], kub.bumagi()[-1]) for g in (2022, 2025) for e in (0, 1, 2)]


def test_top50_raven_polnaya_top_kruga_3_po_naboru_i_poryadku(kub):
    for sid, t, g, e in kletki(kub):
        a, b = v4.top_n(kub, sid, t, g, RASH, e, 0, "n50"), kv3.polnaya_top(kub, sid, t, g, RASH, e, 0)
        assert a["ks"].tolist() == b["ks"].tolist() and np.array_equal(a["ocenki"], b["ocenki"]), (sid, t, g, e)


def test_nabory_Y01_Y04_prefiksy_odnogo_ranzhirovaniya_i_razmery(kub):
    for sid, t, g, e in kletki(kub):
        ks = {n: v4.top_n(kub, sid, t, g, RASH, e, 0, f"n{n}")["ks"].tolist() for n in (20, 100, 200, 500)}
        assert [len(ks[n]) for n in (20, 100, 200, 500)] == [20, 100, 200, 500]
        assert ks[100][:20] == ks[20] and ks[200][:100] == ks[100] and ks[500][:200] == ks[200]
        assert len(set(ks[500])) == 500
        assert len(v4.top_n(kub, sid, t, g, RASH, e, 0, "dolya1")["ks"]) == (700 if sid == "S1" else 233)


def test_Y08_obshchij_nabor_raven_ruchnomu_srednemu_sharpu_17_bumag(kub):
    for sid in ("S1", "S2"):
        sh = np.stack([ko.sharpe_vektor(kub, sid, t, 2023, RASH, 0, 0) for t in kub.bumagi()])
        assert sh.shape[0] == 17
        r = v4.obshchie_n(kub, sid, kub.bumagi(), 2023, RASH, 0, 0, "n50")
        mean = np.round(sh.mean(axis=0), 9)
        assert r["ks"].tolist() == np.argsort(-mean, kind="stable")[:50].tolist() and len(r["ks"]) == 50
        assert not np.array_equal(r["ks"], v4.top_n(kub, sid, kub.bumagi()[0], 2023, RASH, 0, 0, "n50")["ks"])   # общий набор — не набор одной бумаги


def test_Y10_dopushchennye_imeyut_ekspoziciyu_okna_bolshe_5_procentov(kub):
    for sid, t, g, e in kletki(kub)[::3]:
        r = v4.eksp_n(kub, sid, t, g, RASH, e, 0, "n50")
        ex = kv2.ekspoziciya_okna(kub, sid, t, g, RASH, e, r["ks"])
        assert len(r["ks"]) == 50 and (ex > 5.0).all() and r["rezerv"] is False, (sid, t, g, e)
